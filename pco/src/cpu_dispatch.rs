//! Runtime CPU-feature dispatch for pco's hot batch loops.
//!
//! Upstream pco has no explicit SIMD: it relies on the compiler autovectorizing
//! its per-batch loops, which only happens when the crate is compiled with the
//! relevant instruction sets enabled (`-C target-feature=+avx2,+bmi1,+bmi2`, see
//! the build-time warning in `build.rs`). That is fine when you compile pco for
//! the exact machine that will run it, but it does not work for a portable
//! binary that must run on a range of CPUs: such a binary is compiled at a fixed
//! baseline micro-architecture level and would then never use the wider vector
//! units available at runtime.
//!
//! This module resolves that the same way a portable C/C++ codebase does (e.g.
//! ClickHouse's `TargetSpecific.h`): the vectorizable loop bodies are compiled
//! several times — once at the crate baseline and once for each higher x86-64
//! micro-architecture level — and the widest variant supported by the current
//! CPU is selected at runtime. The selection is cached after the first call.
//!
//! Only x86-64 has runtime levels here. On aarch64 the crate baseline already
//! includes NEON (ClickHouse's aarch64 profile targets ARMv8.2), and the higher
//! optional extensions (SVE) are not autovectorization targets, so the baseline
//! is used directly and this module compiles to nothing.

#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::sync::atomic::{AtomicU8, Ordering};

    /// x86-64 micro-architecture level, restricted to the tiers whose extra
    /// instructions actually change the codegen of pco's hot loops.
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum Tier {
        /// The crate compile baseline (whatever `-C target-cpu` / `target-feature` was used).
        Baseline = 0,
        /// x86-64-v3: AVX+AVX2, BMI1/BMI2, FMA, F16C, LZCNT, POPCNT, SSE4.2 (Haswell and later).
        V3 = 1,
        /// x86-64-v4: AVX-512 F/BW/CD/DQ/VL on top of v3 (Skylake-X and later).
        V4 = 2,
    }

    const UNINIT: u8 = 0xff;
    static CACHED: AtomicU8 = AtomicU8::new(UNINIT);

    #[cold]
    #[inline(never)]
    fn detect() -> Tier {
        // The runtime check for a tier must require *every* feature that the
        // correspondingly-compiled trampolines enable via `#[target_feature]`
        // (see `page_latent_decompressor` and `chunk_latent_compressor`). If the
        // check accepted a subset, LLVM would be free to emit an instruction from
        // the wider enabled set that the running CPU or VM does not support and
        // raise `SIGILL`. Keep this in lockstep with those attributes.

        // v3 = the full psABI x86-64-v3 feature set enabled by the `*_v3` trampolines.
        let has_v3 = is_x86_feature_detected!("avx")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi1")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("lzcnt")
            && is_x86_feature_detected!("popcnt")
            && is_x86_feature_detected!("sse4.2");

        // v4 = the AVX-512 subset required by the psABI x86-64-v4 level, enabled by
        // the `*_v4` trampolines on top of the full v3 set.
        if has_v3
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512cd")
            && is_x86_feature_detected!("avx512dq")
            && is_x86_feature_detected!("avx512vl")
        {
            return Tier::V4;
        }
        if has_v3
        {
            return Tier::V3;
        }
        Tier::Baseline
    }

    /// The best tier supported by the running CPU. Cached after the first call.
    #[inline]
    pub fn tier() -> Tier {
        match CACHED.load(Ordering::Relaxed) {
            0 => Tier::Baseline,
            1 => Tier::V3,
            2 => Tier::V4,
            _ => {
                let tier = detect();
                CACHED.store(tier as u8, Ordering::Relaxed);
                tier
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
pub use x86::{tier, Tier};
