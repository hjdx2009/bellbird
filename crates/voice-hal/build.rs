use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=csrc/kleidiai_bridge.h");
    println!("cargo:rerun-if-changed=csrc/kleidiai_bridge.c");
    println!("cargo:rerun-if-changed=csrc/q8_i8mm_kernel.c");
    println!("cargo:rerun-if-changed=csrc/q8_dotprod.c");
    println!("cargo:rerun-if-changed=csrc/sgemm_fp16.c");
    println!("cargo:rerun-if-changed=third_party/kleidiai/VERSION");

    let target_arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let kai_root = manifest_dir.join("third_party/kleidiai");
    let csrc_dir = manifest_dir.join("csrc");

    if target_arch == "aarch64" {
        // Dispatch, portable kernels and packers must run on baseline Armv8-A.
        let mut base = cc::Build::new();
        base.include(&kai_root)
            .include(&csrc_dir)
            .define("VOICE_HAL_ENABLE_KLEIDIAI", "1")
            .opt_level(3)
            .flag("-march=armv8-a")
            .file(csrc_dir.join("kleidiai_bridge.c"))
            .file(kai_root.join("kai/ukernels/matmul/pack/kai_lhs_quant_pack_qai8dxp_f32.c"))
            .file(kai_root.join("kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32p_qsu4c32s1s0.c"))
            .file(kai_root.join(
                "kai/ukernels/matmul/pack/kai_rhs_pack_nxk_qsi4c32ps1s0nrx4_qsu4c32s1s0_neon.c",
            ));
        base.compile("voice_hal_kleidiai_base");

        cc::Build::new()
            .include(&csrc_dir)
            .opt_level(3)
            .flag("-march=armv8-a+fp16")
            .file(csrc_dir.join("sgemm_fp16.c"))
            .compile("voice_hal_fp16");

        let mut dot = cc::Build::new();
        dot.include(&kai_root)
            .include(&csrc_dir)
            .opt_level(3)
            .flag("-march=armv8-a+dotprod")
            .file(csrc_dir.join("q8_dotprod.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x8_qsi4c32p4x8_1x4x32_neon_dotprod_asm.S"));
        dot.compile("voice_hal_kleidiai_dotprod");

        // 2. i8mm microkernel for Snapdragon 8 Elite (SM8750) / 8 Gen 3 (-march=armv8-a+i8mm+dotprod)
        let mut i8mm = cc::Build::new();
        i8mm.include(&kai_root)
            .include(&csrc_dir)
            .opt_level(3)
            .flag("-march=armv8-a+i8mm+dotprod")
            .file(csrc_dir.join("q8_i8mm_kernel.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp4x8_qsi4c32p4x8_8x4x32_neon_i8mm_asm.S"));
        i8mm.compile("voice_hal_kleidiai_i8mm");

        // 3. SME2 microkernels for Snapdragon 8 Elite Gen 5 (SM8850) (-march=armv8-a+sve2+sme2)
        let mut sme2 = cc::Build::new();
        sme2.include(&kai_root)
            .opt_level(3)
            .flag("-march=armv8-a+sve2+sme2")
            .file(kai_root.join("kai/kai_common_sme_asm.S"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1x4_qsi4c32p4vlx4_1x4vl_sme2_dot_asm.S"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa.c"))
            .file(kai_root.join("kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4c32p/kai_matmul_clamp_f32_qai8dxp1vlx4_qsi4c32p4vlx4_1vlx4vl_sme2_mopa_asm.S"));
        sme2.compile("voice_hal_kleidiai_sme2");

        // On Android, Rust passes `-nodefaultlibs`, so link clang_rt builtins for SME ABI (`__arm_tpidr2_save`).
        let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
        if target_os == "android" {
            let compiler = cc::Build::new().get_compiler();
            if let Ok(output) = compiler
                .to_command()
                .arg("--print-libgcc-file-name")
                .output()
            {
                if output.status.success() {
                    let lib_path = PathBuf::from(String::from_utf8_lossy(&output.stdout).trim());
                    if let (Some(dir), Some(stem)) = (lib_path.parent(), lib_path.file_stem()) {
                        let stem_str = stem.to_string_lossy();
                        let lib_name = stem_str.strip_prefix("lib").unwrap_or(&stem_str);
                        println!("cargo:rustc-link-search=native={}", dir.display());
                        println!("cargo:rustc-link-lib=static={lib_name}");
                    }
                }
            }
        }
    } else {
        // Portable reference C kernel for x86_64 / non-ARM64 host dev & verification
        let mut portable = cc::Build::new();
        portable
            .include(&csrc_dir)
            .opt_level(3)
            .file(csrc_dir.join("kleidiai_bridge.c"))
            .file(csrc_dir.join("q8_i8mm_kernel.c"));
        portable.compile("voice_hal_kleidiai_portable");
    }
}
