// =============================================================================
// tile_schedule.rs
//
// read the operator placement requested for this process.
//
// usage:
//  let requested = tile_schedule::request();
// =============================================================================

pub use symbi_march::placement::{Facts, Request, TilePlan, held_in_tile_order, plan};

/// the request of this process's environment (`SYMBI_TILE_SCHEDULE`)
pub fn request() -> Request {
    static REQUEST: std::sync::OnceLock<Request> = std::sync::OnceLock::new();
    *REQUEST.get_or_init(|| match std::env::var("SYMBI_TILE_SCHEDULE").as_deref() {
        Err(_) | Ok("") | Ok("auto") => Request::Auto,
        Ok("order") => Request::TileOrder,
        Ok("flux") => Request::Through(1),
        Ok("flux+update") => Request::Through(2),
        Ok("together") => Request::Through(3),
        Ok(other) => panic!("SYMBI_TILE_SCHEDULE is auto, order, flux, flux+update or together, got `{other}`"),
    })
}

mod batch;
pub use batch::TileActivity;
pub(crate) use batch::{TileBatch, TileMarks};
