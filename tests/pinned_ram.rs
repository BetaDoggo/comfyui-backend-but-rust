//! The pin budget is process-wide. Keep its tests in a separate integration test binary.
use anyhow::Result;
use diffusion::cuda::{self, DevBuf, PinnedBuf, Stream};
use diffusion::offload::{Layout, Plan, Store, WeightSet};
use diffusion::{comfy_memory, st::SafeTensors};

#[test]
fn capped_loaders_share_space_and_preserve_rewritten_weights() -> Result<()> {
    const MIB: usize = 1 << 20;
    assert!(cuda::set_max_pinned_ram(usize::MAX).is_err());
    cuda::set_max_pinned_ram(1)?;
    assert!(cuda::set_max_pinned_ram(2).is_err());
    cuda::init(0)?;
    let st = Stream::new()?;
    // Keep all allocations live while the other workers compete for space.
    let buffers: Vec<_> = std::thread::scope(|scope| {
        let jobs: Vec<_> = (0..8).map(|_| scope.spawn(|| PinnedBuf::alloc(MIB / 4))).collect();
        jobs.into_iter().map(|j| j.join().unwrap().unwrap()).collect()
    });
    assert_eq!(buffers.iter().filter(|b| b.is_pinned()).count(), 4);
    assert_eq!(cuda::pinned_usage(), (MIB, MIB));
    drop(buffers);
    assert_eq!(cuda::pinned_usage(), (0, MIB));
    let small = PinnedBuf::alloc(1)?;
    assert!(small.is_pinned());
    assert!(!PinnedBuf::alloc(MIB)?.is_pinned());
    drop(small);
    let full = PinnedBuf::alloc(MIB)?;
    assert!(full.is_pinned());

    // A real file mapping must not bypass the cap. Drop the caller's handle, evict
    // the VRAM copies and replay from disk, including one unit changed in memory.
    comfy_memory::enable(256 * MIB, 2)?;
    let path = std::env::temp_dir().join(format!("pinned_budget_{}.safetensors", std::process::id()));
    let header = br#"{"weight":{"dtype":"U8","shape":[4096],"data_offsets":[0,4096]}}"#;
    std::fs::write(&path, [&(header.len() as u64).to_le_bytes()[..], header, &[13; 4096]].concat())?;
    let file = SafeTensors::open(&path)?;
    assert!(file.pin("weight").is_none());
    let mut layout = Layout::new();
    layout.raw(&file, "w", &["weight".into()])?;
    let mut set = WeightSet::load("capped", &file, vec![layout; 9], Plan { resident: 0, slots: 2 }, 2)?;
    drop(file);
    let out = DevBuf::alloc(4096)?;
    for pass in 0..2 {
        set.prioritize()?;
        for unit in [0, 7, 1, 6, 2, 3, 5, 8, 4] {
            let ptr = set.acquire(unit, &st)?;
            cuda::memcpy_d2d(out.ptr(), ptr, 4096, &st)?;
            set.release(unit, &st)?;
            let mut bytes = [0; 4096];
            out.download(0, &mut bytes, &st)?;
            assert_eq!(bytes, [if unit == 7 && pass == 1 { 27 } else { 13 }; 4096]);
        }
        comfy_memory::release_all()?;
        if pass == 0 {
            set.quiesce()?;
            out.upload(0, &[27; 4096], &st)?;
            Store::Set(&mut set).write(7, 0, &out, 4096, &st)?;
            set.restart_ring()?;
        }
    }
    drop(set);
    drop(full);
    assert_eq!(cuda::pinned_usage(), (0, MIB));
    std::fs::remove_file(path)?;
    Ok(())
}
