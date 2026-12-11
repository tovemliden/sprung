//! Runtime CPU feature detection.
//!
//! Every kernel has a portable scalar version; SIMD and AMX versions are
//! selected at runtime so one binary runs on any x86-64 (and, later, other
//! architectures).

use std::sync::OnceLock;

/// An instruction-set level a kernel can be dispatched to.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Isa {
    Scalar,
    Avx2,
    Avx512,
    /// AVX-512 plus AMX-TILE/AMX-BF16/AMX-INT8, with tile state granted by the OS.
    Amx,
}

impl Isa {
    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Avx2 => "avx2",
            Isa::Avx512 => "avx512",
            Isa::Amx => "amx",
        }
    }
}

/// Features detected on the running CPU.
#[derive(Clone, Copy, Debug, Default)]
pub struct Features {
    pub avx2: bool,
    /// AVX-512 F + BW + VL + DQ (Skylake-SP baseline and later).
    pub avx512: bool,
    /// AMX tiles usable by this process (CPU support *and* OS permission).
    pub amx: bool,
}

impl Features {
    /// All ISA levels usable on this CPU, lowest first.
    pub fn available(&self) -> Vec<Isa> {
        let mut v = vec![Isa::Scalar];
        if self.avx2 {
            v.push(Isa::Avx2);
        }
        if self.avx512 {
            v.push(Isa::Avx512);
        }
        if self.amx {
            v.push(Isa::Amx);
        }
        v
    }

    pub fn has(&self, isa: Isa) -> bool {
        match isa {
            Isa::Scalar => true,
            Isa::Avx2 => self.avx2,
            Isa::Avx512 => self.avx512,
            Isa::Amx => self.amx,
        }
    }

    /// The best ISA level available.
    pub fn best(&self) -> Isa {
        *self.available().last().unwrap()
    }
}

/// Detected features (cached; the first call also requests AMX tile permission).
pub fn features() -> Features {
    static F: OnceLock<Features> = OnceLock::new();
    *F.get_or_init(detect)
}

#[cfg(target_arch = "x86_64")]
fn detect() -> Features {
    let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma");
    let avx512 = is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
        && is_x86_feature_detected!("avx512dq");
    let amx = avx512 && amx_cpu_support() && amx_os_enable();
    Features { avx2, avx512, amx }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect() -> Features {
    Features::default()
}

/// CPUID.(EAX=7,ECX=0):EDX bits 22 (AMX-BF16), 24 (AMX-TILE), 25 (AMX-INT8).
#[cfg(target_arch = "x86_64")]
fn amx_cpu_support() -> bool {
    use std::arch::x86_64::__cpuid_count;
    let max_leaf = __cpuid_count(0, 0).eax;
    if max_leaf < 7 {
        return false;
    }
    let edx = __cpuid_count(7, 0).edx;
    let bf16 = edx & (1 << 22) != 0;
    let tile = edx & (1 << 24) != 0;
    let int8 = edx & (1 << 25) != 0;
    bf16 && tile && int8
}

/// Linux only enables the 8 KiB AMX tile state for processes that ask for it.
#[cfg(all(target_arch = "x86_64", target_os = "linux"))]
fn amx_os_enable() -> bool {
    const SYS_ARCH_PRCTL: usize = 158;
    const ARCH_REQ_XCOMP_PERM: usize = 0x1023;
    const XFEATURE_XTILEDATA: usize = 18;
    let ret: isize;
    // SAFETY: arch_prctl(ARCH_REQ_XCOMP_PERM) only changes this process's
    // permitted XSAVE features; it touches no memory we own.
    unsafe {
        std::arch::asm!(
            "syscall",
            inlateout("rax") SYS_ARCH_PRCTL as isize => ret,
            in("rdi") ARCH_REQ_XCOMP_PERM,
            in("rsi") XFEATURE_XTILEDATA,
            lateout("rcx") _,
            lateout("r11") _,
            options(nostack),
        );
    }
    ret == 0
}

#[cfg(all(target_arch = "x86_64", not(target_os = "linux")))]
fn amx_os_enable() -> bool {
    false
}
