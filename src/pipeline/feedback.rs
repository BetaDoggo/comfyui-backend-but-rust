//! Native node progress on the engine worker. Loader helpers send completions
//! to this thread, so they never need access to a server or its sockets.
use std::cell::RefCell;

type Observer = Box<dyn FnMut(&'static str, usize, usize) -> bool>;
thread_local! {
    static CURRENT: RefCell<Option<Observer>> = const { RefCell::new(None) };
}

/// Restore the previous callback even if a node unwinds.
pub fn observe<T>(observer: impl FnMut(&'static str, usize, usize) -> bool + 'static, run: impl FnOnce() -> T) -> T {
    struct Restore(Option<Observer>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.replace(self.0.take());
        }
    }
    let _guard = Restore(CURRENT.replace(Some(Box::new(observer))));
    run()
}

pub(crate) fn update(stage: &'static str, done: usize, total: usize) -> anyhow::Result<()> {
    if CURRENT.with_borrow_mut(|f| f.as_mut().is_some_and(|send| !send(stage, done, total))) {
        return Err(super::Cancelled.into());
    }
    Ok(())
}

#[test]
fn cancellation_is_scoped_to_the_node() {
    observe(|_, _, _| true, || {
        let err = observe(|_, _, _| false, || update("load_model", 1, 2)).unwrap_err();
        assert!(err.is::<super::Cancelled>());
        update("load_model", 2, 2).unwrap();
    });
    update("encode_prompt", 1, 2).unwrap();
}
