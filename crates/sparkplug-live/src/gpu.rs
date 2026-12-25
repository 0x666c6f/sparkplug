//! The GPU's sensors through NVML, which is loaded when the server starts and may be missing.
//!
//! Every sensor is optional. What a machine does not have is `None` from then on and is not asked again: a GB10 answers "not
//! supported" for its memory, its memory clock and why it throttles.
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void, CStr, CString};

use crate::schema::{Gpu, Vram};

type Device = *mut c_void;
type Status = c_int;

const SUCCESS: Status = 0;
/// Answers that will not change: not supported, no permission, function not found.
const NEVER: [Status; 3] = [3, 4, 13];
const NOT_FOUND: Status = 6;
const INSUFFICIENT_SIZE: Status = 7;
const TEMPERATURE_GPU: c_int = 0;
const CLOCK_SM: c_int = 1;
const CLOCK_MEM: c_int = 2;

/// Why the clock is lower than it could be: `nvmlClocksEventReason*`, of which idling and settings are no fault.
const REASONS: [(u64, &str); 5] = [(0x04, "sw_power_cap"), (0x08, "hw_slowdown"), (0x20, "sw_thermal"), (0x40, "hw_thermal"), (0x80, "power_brake")];
const NAMES: [&str; 5] = [REASONS[0].1, REASONS[1].1, REASONS[2].1, REASONS[3].1, REASONS[4].1];
/// The sign that stands in for them where the GPU gives none: the clock is this far below the highest one seen while it works.
const LOW_CLOCK: f64 = 0.8;
const WORKING: f64 = 0.5;

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct Utilization {
    gpu: c_uint,
    memory: c_uint,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct MemoryInfo {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

/// `nvmlProcessInfo_t` of versions 2 and 3.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct ProcessInfo {
    pid: c_uint,
    memory: c_ulonglong,
    gpu_instance: c_uint,
    compute_instance: c_uint,
}

/// `nvmlProcessUtilizationSample_t`.
#[repr(C)]
#[derive(Default, Clone, Copy)]
pub(crate) struct ProcessLoad {
    pid: c_uint,
    at: c_ulonglong,
    sm: c_uint,
    memory: c_uint,
    encoder: c_uint,
    decoder: c_uint,
}

type OneNumber = unsafe extern "C" fn(Device, *mut c_uint) -> Status;
type OneOf = unsafe extern "C" fn(Device, c_int, *mut c_uint) -> Status;

/// The functions that are asked, each of which a library may lack.
#[derive(Default, Clone, Copy)]
pub(crate) struct Functions {
    pub name: Option<unsafe extern "C" fn(Device, *mut c_char, c_uint) -> Status>,
    pub temperature: Option<OneOf>,
    pub power: Option<OneNumber>,
    pub utilization: Option<unsafe extern "C" fn(Device, *mut Utilization) -> Status>,
    pub clock: Option<OneOf>,
    pub memory_clock: Option<OneOf>,
    pub max_clock: Option<OneOf>,
    pub reasons: Option<unsafe extern "C" fn(Device, *mut c_ulonglong) -> Status>,
    pub processes: Option<unsafe extern "C" fn(Device, *mut c_uint, *mut ProcessInfo) -> Status>,
    pub memory: Option<unsafe extern "C" fn(Device, *mut MemoryInfo) -> Status>,
    pub loads: Option<unsafe extern "C" fn(Device, *mut ProcessLoad, *mut c_uint, c_ulonglong) -> Status>,
}

/// What other programs have lately computed on the GPU, by the driver's count of each process. It has shaders in it as well as
/// kernels: both keep a step waiting. A program that only holds memory is not on the driver's list, and has none of it.
///
/// While one program computes, the driver counts too little for the others. On a GB10 one that computed for 40 % of the time was shown
/// with nothing beside the steps of this server, and one that did for 96 % with 17 to 37 % beside a program that computed all the time
/// `[MEASURED: driver 580.196.07]`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Load {
    /// The part of the GPU's time that they had, all together.
    pub share: f64,
    /// The process that had the most of it, 0 if none had any.
    pub most: u32,
}

/// What the sensors said.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Sensors {
    pub gpu: Gpu,
    /// `None` if nobody asked, and where the driver does not say or does not know which process is this one.
    pub beside: Option<Load>,
    /// The programs of `gpu.other_processes`, if somebody asked.
    pub programs: Vec<u32>,
    pub vram: Option<Vram>,
    /// All that `gpu.throttle` can hold here.
    pub reasons: &'static [&'static str],
}

pub(crate) struct Sensor {
    f: Functions,
    device: Device,
    name: String,
    pid: u32,
    highest_clock: u32,
    /// Keeps the library, whose functions are above.
    _library: Option<Library>,
}

// SAFETY: NVML may be called from any thread, and `device` is a handle that only NVML looks into.
unsafe impl Send for Sensor {}

/// Asks one sensor. An answer that will not change takes the function out of the table.
fn ask<F: Copy, T: Default>(f: &mut Option<F>, call: impl FnOnce(F, &mut T) -> Status) -> Option<T> {
    let mut out = T::default();
    match call((*f)?, &mut out) {
        SUCCESS => Some(out),
        status => {
            if NEVER.contains(&status) {
                *f = None;
            }
            None
        }
    }
}

impl Sensor {
    /// The GPU that CUDA calls its first one, if there is NVML. Nothing is loaded when `CUDA_VISIBLE_DEVICES` names no device. With
    /// GPUs of different kinds the two libraries count alike only under `CUDA_DEVICE_ORDER=PCI_BUS_ID`.
    pub fn open() -> Option<Sensor> {
        let visible = std::env::var("CUDA_VISIBLE_DEVICES").ok();
        let first = visible.as_deref().map_or("0", |v| v.split(',').next().unwrap_or("").trim());
        if first.is_empty() || first.starts_with('-') {
            return None;
        }
        let (library, f, device) = Library::open(first)?;
        Some(Sensor::new(f, device, Some(library)))
    }

    pub fn new(mut f: Functions, device: Device, library: Option<Library>) -> Sensor {
        let name = ask(&mut f.name, |f, out: &mut Name| {
            // SAFETY: the buffer is as long as the call is told.
            unsafe { f(device, out.0.as_mut_ptr().cast(), out.0.len() as c_uint) }
        });
        let name = name.and_then(|n| CStr::from_bytes_until_nul(&n.0).ok().map(|s| s.to_string_lossy().into_owned()));
        Sensor { f, device, name: name.unwrap_or_else(|| "GPU".into()), pid: std::process::id(), highest_clock: 0, _library: library }
    }

    /// `beside`: also what other programs compute, for which the driver takes its time.
    pub fn read(&mut self, beside: bool) -> Sensors {
        let (d, f) = (self.device, &mut self.f);
        // SAFETY, for all of them: `d` is the handle that NVML gave for this device, and every pointer is to a value of the type that
        // the function writes, which lives until it returns.
        let temperature = ask(&mut f.temperature, |f, out| unsafe { f(d, TEMPERATURE_GPU, out) });
        let power = ask(&mut f.power, |f, out| unsafe { f(d, out) });
        let utilization = ask(&mut f.utilization, |f, out: &mut Utilization| unsafe { f(d, out) }).map(|u| u.gpu as f64 / 100.0);
        let clock = ask(&mut f.clock, |f, out| unsafe { f(d, CLOCK_SM, out) });
        let memory_clock = ask(&mut f.memory_clock, |f, out| unsafe { f(d, CLOCK_MEM, out) });
        let max_clock = ask(&mut f.max_clock, |f, out| unsafe { f(d, CLOCK_SM, out) });
        let reasons = ask(&mut f.reasons, |f, out| unsafe { f(d, out) });
        let vram = ask(&mut f.memory, |f, out: &mut MemoryInfo| unsafe { f(d, out) });
        let mut programs = vec![];
        let (others, ours) = self.others(beside.then_some(&mut programs)).unzip();
        let beside = if beside && ours == Some(true) { self.beside() } else { None };
        let works = utilization.unwrap_or(0.0) >= WORKING;
        if works {
            self.highest_clock = self.highest_clock.max(clock.unwrap_or(0));
        }
        let throttle = match (reasons, clock) {
            (Some(bits), _) => Some(REASONS.iter().filter(|(bit, _)| bits & bit != 0).map(|(_, name)| name.to_string()).collect()),
            (None, Some(clock)) if self.f.reasons.is_none() => {
                let low = works && (clock as f64) < LOW_CLOCK * self.highest_clock as f64;
                Some(if low { vec!["low_clock".to_string()] } else { vec![] })
            }
            _ => None,
        };
        let gpu = Gpu {
            name: self.name.clone(),
            temperature_c: temperature.map(f64::from),
            power_w: power.map(|mw: c_uint| mw as f64 / 1000.0),
            utilization,
            sm_clock_mhz: clock,
            sm_clock_max_mhz: max_clock,
            memory_clock_mhz: memory_clock,
            throttle,
            other_processes: others,
        };
        let vram = vram.map(|m| Vram { total_bytes: m.total, used_bytes: m.used, free_bytes: m.free });
        Sensors { gpu, beside, programs, vram, reasons: if self.f.reasons.is_some() { &NAMES } else { &["low_clock"] } }
    }

    /// Programs besides this one that can compute on the GPU, whether they do or not. In a container the numbers are not ours: one of
    /// them is this process all the same, and nobody can say which. That is told as well. `which`: room for those that are not this one.
    fn others(&mut self, which: Option<&mut Vec<u32>>) -> Option<(u32, bool)> {
        const ROOM: usize = 64;
        let (d, pid) = (self.device, self.pid);
        let mut list = [ProcessInfo::default(); ROOM];
        let n = ask(&mut self.f.processes, |f, n: &mut c_uint| {
            *n = ROOM as c_uint;
            // SAFETY: `list` has room for the `n` entries that the call is told.
            match unsafe { f(d, n, list.as_mut_ptr()) } {
                INSUFFICIENT_SIZE => SUCCESS, // `n` is how many there are
                status => status,
            }
        })?;
        let list = &list[..(n as usize).min(ROOM)];
        let ours = list.iter().any(|p| p.pid == pid);
        if let Some(which) = which {
            which.extend(list.iter().map(|p| p.pid).filter(|p| *p != pid));
        }
        Some((if ours || n > 0 { n - 1 } else { 0 }, ours))
    }

    /// NVML would have the stamp of the last answer, to count from there. On a GB10 that changes nothing, and the clock of the stamps
    /// jumps by hours from one second to the next `[MEASURED: driver 580.196.07]`. So it is given none, and says what was of late.
    fn beside(&mut self) -> Option<Load> {
        const ROOM: usize = 256;
        let (d, pid) = (self.device, self.pid);
        let mut list = [ProcessLoad::default(); ROOM];
        let n = ask(&mut self.f.loads, |f, n: &mut c_uint| {
            *n = ROOM as c_uint;
            // SAFETY: `list` has room for the `n` entries that the call is told.
            match unsafe { f(d, list.as_mut_ptr(), n, 0) } {
                NOT_FOUND => {
                    *n = 0; // no process had any of it
                    SUCCESS
                }
                status => status,
            }
        })?;
        let list = &list[..(n as usize).min(ROOM)];
        let others = list.iter().filter(|p| p.pid != pid && p.sm > 0);
        let most = others.clone().max_by_key(|p| p.sm).map_or(0, |p| p.pid);
        Some(Load { share: others.map(|p| p.sm.min(100)).sum::<u32>() as f64 / 100.0, most })
    }
}

struct Name([u8; 96]);
impl Default for Name {
    fn default() -> Self {
        Name([0; 96])
    }
}

/// The library, open and initialised.
pub(crate) struct Library {
    handle: *mut c_void,
}

impl Library {
    fn open(device: &str) -> Option<(Library, Functions, Device)> {
        // SAFETY: loads the driver's library, whose initialisers have no requirements.
        let handle = unsafe { libc::dlopen(c"libnvidia-ml.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return None;
        }
        // SAFETY, for every use below: the names are those of nvml.h, and the types those that it declares for them.
        macro_rules! function {
            ($($name:literal),+) => {
                [$($name),+].into_iter().map(|n| unsafe { libc::dlsym(handle, n.as_ptr()) }).find(|p| !p.is_null()).map(|p| unsafe { std::mem::transmute(p) })
            };
        }
        let init: Option<unsafe extern "C" fn() -> Status> = function!(c"nvmlInit_v2");
        // SAFETY: a call without arguments.
        if init.map(|f| unsafe { f() }) != Some(SUCCESS) {
            // SAFETY: nothing of the library is in use.
            unsafe { libc::dlclose(handle) };
            return None;
        }
        let library = Library { handle };
        let by_index: Option<unsafe extern "C" fn(c_uint, *mut Device) -> Status> = function!(c"nvmlDeviceGetHandleByIndex_v2");
        let by_uuid: Option<unsafe extern "C" fn(*const c_char, *mut Device) -> Status> = function!(c"nvmlDeviceGetHandleByUUID");
        let mut d: Device = std::ptr::null_mut();
        let found = match device.parse::<c_uint>() {
            // SAFETY: `d` is written by the call.
            Ok(i) => unsafe { by_index?(i, &mut d) },
            Err(_) => {
                let uuid = CString::new(device).ok()?;
                // SAFETY: `uuid` ends with a zero, `d` is written by the call.
                unsafe { by_uuid?(uuid.as_ptr(), &mut d) }
            }
        };
        if found != SUCCESS {
            return None;
        }
        let f = Functions {
            name: function!(c"nvmlDeviceGetName"),
            temperature: function!(c"nvmlDeviceGetTemperature"),
            power: function!(c"nvmlDeviceGetPowerUsage"),
            utilization: function!(c"nvmlDeviceGetUtilizationRates"),
            clock: function!(c"nvmlDeviceGetClockInfo"),
            memory_clock: function!(c"nvmlDeviceGetClockInfo"),
            max_clock: function!(c"nvmlDeviceGetMaxClockInfo"),
            reasons: function!(c"nvmlDeviceGetCurrentClocksEventReasons", c"nvmlDeviceGetCurrentClocksThrottleReasons"),
            processes: function!(c"nvmlDeviceGetComputeRunningProcesses_v3", c"nvmlDeviceGetComputeRunningProcesses_v2"),
            memory: function!(c"nvmlDeviceGetMemoryInfo"),
            loads: function!(c"nvmlDeviceGetProcessUtilization"),
        };
        Some((library, f, d))
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        // SAFETY: the library was initialised once, and nobody calls it after the sensor that owns it. It stays loaded: the driver
        // may have threads in it.
        unsafe {
            let shutdown = libc::dlsym(self.handle, c"nvmlShutdown".as_ptr());
            if !shutdown.is_null() {
                std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> Status>(shutdown)();
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::SeqCst};

    /// A made-up GPU behind the pointer that NVML calls a device: what each function answers, and how often it was asked.
    #[derive(Default)]
    pub(crate) struct Fake {
        pub temperature: Answer,
        pub power: Answer,
        pub busy: Answer,
        pub clock: Answer,
        pub memory_clock: Answer,
        pub max_clock: Answer,
        pub reasons: Answer,
        pub processes: Answer,
        pub ours: AtomicU32,
        pub memory: Answer,
        /// Percent of the GPU's time that process 100,001 has. This one has the rest.
        pub loads: Answer,
    }

    #[derive(Default)]
    pub(crate) struct Answer {
        status: AtomicU32,
        value: AtomicU64,
        asked: AtomicU32,
    }

    impl Answer {
        pub fn set(&self, status: Status, value: u64) {
            self.status.store(status as u32, SeqCst);
            self.value.store(value, SeqCst);
        }
        fn give(&self, out: impl FnOnce(u64)) -> Status {
            self.asked.fetch_add(1, SeqCst);
            out(self.value.load(SeqCst));
            self.status.load(SeqCst) as Status
        }
        fn asked(&self) -> u32 {
            self.asked.load(SeqCst)
        }
    }

    fn fake<'a>(d: Device) -> &'a Fake {
        // SAFETY: the tests below pass a `Fake` that lives as long as the sensor.
        unsafe { &*(d as *const Fake) }
    }
    unsafe extern "C" fn name(_: Device, out: *mut c_char, _: c_uint) -> Status {
        // SAFETY: the buffer has 96 bytes.
        unsafe { std::ptr::copy_nonoverlapping(c"NVIDIA GB10".as_ptr(), out, 12) };
        SUCCESS
    }
    macro_rules! number {
        ($name:ident, $field:ident) => {
            unsafe extern "C" fn $name(d: Device, out: *mut c_uint) -> Status {
                // SAFETY: a pointer to a number, as in NVML.
                fake(d).$field.give(|v| unsafe { *out = v as c_uint })
            }
        };
    }
    number!(power, power);
    unsafe extern "C" fn temperature(d: Device, _: c_int, out: *mut c_uint) -> Status {
        // SAFETY: as above.
        fake(d).temperature.give(|v| unsafe { *out = v as c_uint })
    }
    unsafe extern "C" fn clock(d: Device, which: c_int, out: *mut c_uint) -> Status {
        let of = if which == CLOCK_SM { &fake(d).clock } else { &fake(d).memory_clock };
        // SAFETY: as above.
        of.give(|v| unsafe { *out = v as c_uint })
    }
    unsafe extern "C" fn max_clock(d: Device, _: c_int, out: *mut c_uint) -> Status {
        // SAFETY: as above.
        fake(d).max_clock.give(|v| unsafe { *out = v as c_uint })
    }
    unsafe extern "C" fn utilization(d: Device, out: *mut Utilization) -> Status {
        // SAFETY: as above.
        fake(d).busy.give(|v| unsafe { *out = Utilization { gpu: v as c_uint, memory: 1 } })
    }
    unsafe extern "C" fn reasons(d: Device, out: *mut c_ulonglong) -> Status {
        // SAFETY: as above.
        fake(d).reasons.give(|v| unsafe { *out = v })
    }
    unsafe extern "C" fn processes(d: Device, n: *mut c_uint, list: *mut ProcessInfo) -> Status {
        // SAFETY: `list` has room for `n` entries.
        fake(d).processes.give(|v| unsafe {
            for i in 0..(v as c_uint).min(*n) as usize {
                let pid = if i == 0 { fake(d).ours.load(SeqCst) } else { 100_000 + i as u32 };
                *list.add(i) = ProcessInfo { pid, ..Default::default() };
            }
            *n = v as c_uint;
        })
    }
    unsafe extern "C" fn memory(d: Device, out: *mut MemoryInfo) -> Status {
        // SAFETY: as above.
        fake(d).memory.give(|v| unsafe { *out = MemoryInfo { total: v, free: v / 4, used: v - v / 4 } })
    }

    unsafe extern "C" fn loads(d: Device, list: *mut ProcessLoad, n: *mut c_uint, _: c_ulonglong) -> Status {
        // SAFETY: `list` has room for the two entries.
        fake(d).loads.give(|v| unsafe {
            let of = |pid, sm| ProcessLoad { pid, sm, ..Default::default() };
            *list = of(fake(d).ours.load(SeqCst), 100 - v as c_uint);
            *list.add(1) = of(100_001, v as c_uint);
            *n = 2;
        })
    }

    /// A sensor on `f`, which has to outlive it.
    pub(crate) fn sensor(f: &Fake) -> Sensor {
        let table = Functions {
            name: Some(name),
            temperature: Some(temperature),
            power: Some(power),
            utilization: Some(utilization),
            clock: Some(clock),
            memory_clock: Some(clock),
            max_clock: Some(max_clock),
            reasons: Some(reasons),
            processes: Some(processes),
            memory: Some(memory),
            loads: Some(loads),
        };
        Sensor::new(table, f as *const Fake as Device, None)
    }

    /// A GB10 at work: no memory, no memory clock and no reasons.
    pub(crate) fn gb10() -> Fake {
        let f = Fake::default();
        f.temperature.set(SUCCESS, 61);
        f.power.set(SUCCESS, 58_500);
        f.busy.set(SUCCESS, 96);
        f.clock.set(SUCCESS, 2400);
        f.max_clock.set(SUCCESS, 2500);
        f.processes.set(SUCCESS, 1);
        f.ours.store(std::process::id(), SeqCst);
        for missing in [&f.memory_clock, &f.reasons, &f.memory] {
            missing.set(3, 77);
        }
        f
    }

    #[test]
    fn a_sensor_that_is_not_supported_is_null_and_not_asked_again() {
        let f = gb10();
        let mut s = sensor(&f);
        for _ in 0..5 {
            let r = s.read(true);
            assert_eq!(r.vram, None);
            let want = Gpu {
                name: "NVIDIA GB10".into(),
                temperature_c: Some(61.0),
                power_w: Some(58.5),
                utilization: Some(0.96),
                sm_clock_mhz: Some(2400),
                sm_clock_max_mhz: Some(2500),
                memory_clock_mhz: None,
                throttle: Some(vec![]),
                other_processes: Some(0),
            };
            assert_eq!(r.gpu, want);
        }
        assert_eq!([&f.memory_clock, &f.reasons, &f.memory].map(Answer::asked), [1; 3]);
        assert_eq!([&f.temperature, &f.power, &f.busy, &f.clock, &f.max_clock, &f.processes].map(Answer::asked), [5; 6]);
    }

    /// A timeout or a lost GPU may pass; a function that the library lacks does not come back.
    #[test]
    fn a_sensor_that_fails_once_is_asked_again() {
        let f = gb10();
        let mut s = sensor(&f);
        f.power.set(10, 0);
        f.temperature.set(13, 0);
        assert_eq!((s.read(true).gpu.power_w, s.read(true).gpu.temperature_c), (None, None));
        f.power.set(SUCCESS, 40_000);
        f.temperature.set(SUCCESS, 40_000);
        let r = s.read(true).gpu;
        assert_eq!((r.power_w, r.temperature_c), (Some(40.0), None));
        assert_eq!((f.power.asked(), f.temperature.asked()), (3, 1));
        let mut none = Sensor::new(Functions::default(), std::ptr::null_mut(), None);
        let r = none.read(true);
        assert_eq!((r.gpu.name.as_str(), r.gpu.throttle, r.gpu.utilization, r.vram), ("GPU", None, None, None));
    }

    #[test]
    fn the_reasons_have_names_and_idling_is_none() {
        let f = gb10();
        let mut s = sensor(&f);
        for (bits, want) in [
            (0, vec![]),
            (0x1, vec![]),
            (0x4 | 0x1, vec!["sw_power_cap"]),
            (0xEC, vec!["sw_power_cap", "hw_slowdown", "sw_thermal", "hw_thermal", "power_brake"]),
        ] {
            f.reasons.set(SUCCESS, bits);
            assert_eq!(s.read(true).gpu.throttle.unwrap(), want, "{bits:#x}");
        }
        // With reasons there is no guessing from the clock.
        f.clock.set(SUCCESS, 300);
        f.reasons.set(SUCCESS, 0);
        assert_eq!(s.read(true).gpu.throttle, Some(vec![]));
    }

    #[test]
    fn a_low_clock_is_a_sign_only_while_the_gpu_works() {
        let f = gb10();
        let mut s = sensor(&f);
        s.read(true);
        let mut at = |clock, busy| {
            f.clock.set(SUCCESS, clock);
            f.busy.set(SUCCESS, busy);
            s.read(true).gpu.throttle.unwrap()
        };
        assert_eq!(at(1930, 96), [""; 0], "above 80 % of 2,400 MHz");
        assert_eq!(at(1910, 96), ["low_clock"]);
        assert_eq!(at(400, 0), [""; 0], "it idles");
    }

    /// A cold GPU with little to do may run faster than one that works can for long.
    #[test]
    fn the_clock_of_a_gpu_that_idles_is_no_measure() {
        let f = gb10();
        let mut s = sensor(&f);
        let mut at = |clock, busy| {
            f.clock.set(SUCCESS, clock);
            f.busy.set(SUCCESS, busy);
            s.read(true).gpu.throttle.unwrap()
        };
        assert_eq!(at(3_000, 10), [""; 0]);
        assert_eq!(at(2_300, 96), [""; 0], "the best clock it has had at work");
        assert_eq!(at(2_400, 96), [""; 0]);
        assert_eq!(at(1_900, 96), ["low_clock"]);
    }

    #[test]
    fn other_programs_on_the_gpu_are_counted() {
        let f = gb10();
        let mut s = sensor(&f);
        f.processes.set(SUCCESS, 3);
        assert_eq!(s.read(true).gpu.other_processes, Some(2));
        // In a container the numbers are those of the host. One of the three is this process all the same.
        f.ours.store(1, SeqCst);
        assert_eq!(s.read(true).gpu.other_processes, Some(2));
        f.processes.set(SUCCESS, 0);
        assert_eq!(s.read(true).gpu.other_processes, Some(0));
        f.processes.set(INSUFFICIENT_SIZE, 90);
        assert_eq!(s.read(true).gpu.other_processes, Some(89));
    }

    #[test]
    fn a_program_that_computes_is_told_from_one_that_holds_memory() {
        let f = gb10();
        let mut s = sensor(&f);
        f.processes.set(SUCCESS, 3);
        let mut at = |status, percent| {
            f.loads.set(status, percent);
            let r = s.read(true);
            assert_eq!(r.gpu.other_processes, Some(2));
            r.beside
        };
        let idle = Some(Load { share: 0.0, most: 0 });
        assert_eq!(at(SUCCESS, 0), idle, "this process alone");
        assert_eq!(at(SUCCESS, 40), Some(Load { share: 0.4, most: 100_001 }));
        assert_eq!(at(NOT_FOUND, 0), idle, "nobody computes");
        assert_eq!(at(10, 40), None, "it may answer the next time");
        assert_eq!(at(SUCCESS, 100), Some(Load { share: 1.0, most: 100_001 }));
        assert_eq!((s.read(true).programs, s.read(false).programs), (vec![100_001, 100_002], vec![]), "all but this one, if somebody asks");
    }

    #[test]
    fn what_others_compute_is_unknown_where_nobody_can_say() {
        let f = gb10();
        let mut s = sensor(&f);
        f.processes.set(SUCCESS, 2);
        f.loads.set(SUCCESS, 40);
        assert_eq!((s.read(false).beside, f.loads.asked()), (None, 0), "nobody wants to know");
        // In a container this process is not to be found on the list, and what it computes would count as that of another.
        f.ours.store(1, SeqCst);
        assert_eq!((s.read(true).beside, f.loads.asked()), (None, 0));
        f.ours.store(std::process::id(), SeqCst);
        f.loads.set(3, 0);
        assert_eq!((s.read(true).beside, s.read(true).beside, f.loads.asked()), (None, None, 1), "not supported");
    }

    #[test]
    fn a_discrete_gpu_says_how_full_its_memory_is() {
        let f = gb10();
        f.memory.set(SUCCESS, 4000);
        assert_eq!(sensor(&f).read(true).vram, Some(Vram { total_bytes: 4000, used_bytes: 3000, free_bytes: 1000 }));
    }
}
