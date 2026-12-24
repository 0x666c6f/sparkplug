//! Routes of the program beside the API that a server which stops does not wait for.
//!
//! What a client of the API was promised it gets: a server that stops lets every answer out, however long the client
//! takes to read it, as far as whoever stops the server has the time. A page to look at the server with has no
//! such claim, and somebody whose browser hangs must not hold up a restart.
use std::net::SocketAddr;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use axum::extract::connect_info::ConnectInfo;
use axum::extract::{Request, State};
use axum::http::{header, HeaderValue};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::Router;
use tokio::sync::watch;

use crate::conn::{self, Held};
use crate::{ApiError, AppState};

/// Makes routes for the `extra` of [`serve_with`](crate::serve_with) into ones that can be broken off. They learn who asks,
/// as a `ConnectInfo<SocketAddr>` among the extensions of the request. Each of their answers is the last one on its
/// connection, so none of the API is ever on the way there when it is broken off.
#[derive(Clone)]
pub struct Aside(Arc<Inner>);

struct Inner {
    /// Connections whose last request was for one of the routes.
    open: Mutex<Vec<Held>>,
    over: watch::Sender<bool>,
}

impl Default for Aside {
    fn default() -> Self {
        Aside(Arc::new(Inner { open: Mutex::default(), over: watch::Sender::new(false) }))
    }
}

impl Aside {
    pub fn routes(&self, routes: Router<AppState>) -> Router<AppState> {
        routes.layer(middleware::from_fn_with_state(self.clone(), beside))
    }

    /// Gives up every answer of these routes that is not all with its client, and every later one. Their connections are
    /// closed: at once if the server waits for the client to read, and otherwise with the next that there is to write.
    pub fn break_off(&self) {
        self.0.over.send_replace(true);
        let open = std::mem::take(&mut *self.open());
        open.iter().filter_map(Held::get).for_each(|conn| conn.abort());
    }

    fn open(&self) -> MutexGuard<'_, Vec<Held>> {
        self.0.open.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Remembers a connection for as long as it is open.
    fn note(&self, conn: &conn::Conn) {
        let mut open = self.open();
        // One in the place of another costs no memory: there are as many as are open, and those that have closed since.
        open.retain(|held| held.get().is_some());
        open.push(conn.held());
    }
}

async fn beside(State(aside): State<Aside>, mut req: Request, next: Next) -> Response {
    let conn = conn::of(&req);
    if let Some(conn) = &conn {
        if let Some(peer) = conn.peer() {
            req.extensions_mut().insert(ConnectInfo::<SocketAddr>(peer));
        }
        aside.note(conn);
    }
    let mut over = aside.0.over.subscribe();
    let mut answer = tokio::select! {
        biased;
        _ = over.wait_for(|over| *over) => {
            if let Some(conn) = &conn {
                conn.abort();
            }
            ApiError::shutting_down().into_response()
        }
        answer = next.run(req) => answer,
    };
    answer.headers_mut().insert(header::CONNECTION, HeaderValue::from_static("close"));
    answer
}
