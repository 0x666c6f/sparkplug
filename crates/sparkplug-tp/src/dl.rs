//! Loading shared libraries at run time: the only way a foreign library enters the process.
//! The calls into what is loaded live in [`crate::provider`] and, with the `rdma` feature, in
//! `verbs`, which also maps the exchange window that an adapter writes; the other `unsafe` blocks
//! of the crate are the socket and affinity calls and the mailbox slots of `tcp`.
use std::ffi::{c_void, CString};
use std::fmt;

/// Why a library or a symbol could not be used.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DlError {
    /// None of the names could be loaded; `detail` is what the loader said of each.
    NotFound { tried: Vec<String>, detail: String },
    /// The library is loaded but does not export the symbol.
    MissingSymbol { library: String, symbol: String },
}

impl fmt::Display for DlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}
impl std::error::Error for DlError {}

/// A library loaded with `dlopen(RTLD_NOW | RTLD_LOCAL)`.
///
/// It is never closed: rdma-core and NCCL start threads and register exit handlers, and code
/// that may still run must stay mapped.
pub struct Library {
    handle: *mut c_void,
    name: String,
}

// SAFETY: `dlsym` on a handle is thread-safe (POSIX), and the handle is never closed.
unsafe impl Send for Library {}
// SAFETY: as above; the struct has no interior mutability.
unsafe impl Sync for Library {}

impl fmt::Debug for Library {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Library({})", self.name)
    }
}

impl Library {
    /// Loads the first of `candidates` the dynamic loader finds.
    #[cfg(unix)]
    pub fn open(candidates: &[&str]) -> Result<Self, DlError> {
        let mut said: Vec<String> = Vec::new();
        for name in candidates {
            // An empty name is the program itself to the loader, and no file name has a NUL in it.
            let Some(c_name) = CString::new(*name).ok().filter(|name| !name.is_empty()) else {
                said.push(format!("{name:?} names no library"));
                continue;
            };
            // SAFETY: `c_name` is NUL-terminated and outlives the call. RTLD_LOCAL keeps the
            // library's symbols out of the global namespace, RTLD_NOW reports a library with
            // unresolved symbols here instead of at the first call.
            let handle = unsafe { libc::dlopen(c_name.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
            if !handle.is_null() {
                return Ok(Library { handle, name: (*name).to_string() });
            }
            // SAFETY: `dlerror` returns NULL or a NUL-terminated string owned by the loader,
            // valid until the next loader call on this thread.
            said.push(unsafe {
                let message = libc::dlerror();
                if message.is_null() {
                    format!("{name}: no reason given")
                } else {
                    std::ffi::CStr::from_ptr(message).to_string_lossy().into_owned()
                }
            });
        }
        Err(DlError::NotFound { tried: candidates.iter().map(|s| (*s).to_string()).collect(), detail: said.join("; ") })
    }

    /// There is no `dlopen` here: every provider is reported missing and the plan is TP = 1.
    #[cfg(not(unix))]
    pub fn open(candidates: &[&str]) -> Result<Self, DlError> {
        Err(DlError::NotFound { tried: candidates.iter().map(|s| (*s).to_string()).collect(), detail: "no dlopen on this platform".into() })
    }

    /// The name the library was loaded under.
    pub fn name(&self) -> &str {
        &self.name
    }

    fn address(&self, symbol: &str) -> Option<*mut c_void> {
        let c_symbol = CString::new(symbol).ok()?;
        #[cfg(unix)]
        // SAFETY: the handle came from `dlopen` and is never closed; `c_symbol` is NUL-terminated.
        let address = unsafe { libc::dlsym(self.handle, c_symbol.as_ptr()) };
        #[cfg(not(unix))]
        let address = {
            let _ = (&c_symbol, self.handle);
            std::ptr::null_mut::<c_void>()
        };
        (!address.is_null()).then_some(address)
    }

    /// Whether the library exports `symbol`.
    pub fn has(&self, symbol: &str) -> bool {
        self.address(symbol).is_some()
    }

    /// The function `symbol` as a function pointer of type `T`.
    ///
    /// # Safety
    /// `T` must be the `extern "C"` function pointer type that matches the library's definition
    /// of `symbol`.
    pub unsafe fn function<T: Copy>(&self, symbol: &str) -> Result<T, DlError> {
        assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>(), "T must be a function pointer");
        let address = self.address(symbol).ok_or_else(|| DlError::MissingSymbol { library: self.name.clone(), symbol: symbol.to_string() })?;
        // SAFETY: `T` is pointer-sized (checked above) and, by the caller's contract, the type of this symbol.
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_library_is_reported_with_every_name_tried() {
        let err = Library::open(&["libsparkplug-no-such-library.so.9", "libsparkplug-no-such-library.so"]).unwrap_err();
        match err {
            DlError::NotFound { tried, .. } => assert_eq!(tried.len(), 2),
            other => panic!("unexpected {other:?}"),
        }
    }

    /// The first name is the usual one: why it did not load must not get lost behind the last.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_reason_of_every_name_is_kept() {
        let DlError::NotFound { detail, .. } = Library::open(&["libsparkplug-first.so.9", "libsparkplug-second.so"]).unwrap_err() else { panic!() };
        assert!(detail.contains("libsparkplug-first.so.9") && detail.contains("libsparkplug-second.so"), "{detail}");
    }

    /// `dlopen("")` is a handle of the running program, which has every symbol that this one links.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_name_that_is_none_does_not_load_the_program_itself() {
        for name in ["", "libc\0.so.6"] {
            let refused = Library::open(&[name]).unwrap_err();
            assert_eq!(refused, DlError::NotFound { tried: vec![name.into()], detail: format!("{name:?} names no library") });
        }
        assert_eq!(Library::open(&["", "libc.so.6"]).unwrap().name(), "libc.so.6", "the next name counts");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_loaded_library_resolves_and_calls_a_function() {
        let libc_so = Library::open(&["libc.so.6"]).expect("the C library is always there");
        assert_eq!(libc_so.name(), "libc.so.6");
        assert!(libc_so.has("strlen") && !libc_so.has("sparkplug_no_such_symbol"));
        type Strlen = unsafe extern "C" fn(*const std::ffi::c_char) -> usize;
        // SAFETY: `strlen` has this signature, and the argument is NUL-terminated.
        let n = unsafe { libc_so.function::<Strlen>("strlen").unwrap()(c"sparkplug".as_ptr()) };
        assert_eq!(n, 9);
        // SAFETY: the symbol does not exist, so no pointer is produced.
        let missing = unsafe { libc_so.function::<Strlen>("sparkplug_no_such_symbol") };
        assert_eq!(missing.unwrap_err(), DlError::MissingSymbol { library: "libc.so.6".into(), symbol: "sparkplug_no_such_symbol".into() });
    }
}
