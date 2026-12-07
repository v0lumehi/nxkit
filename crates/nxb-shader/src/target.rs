//! Compile conventions per target (design-v2 9.2): the flags of Apple's compiler and the record string that names
//! them in the reflection JSON and the Metal cache key. In V: a change here changes output identity.

use nxb_model::Target;

/// How shaders of one target are compiled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TargetConv {
    /// The target.
    pub target: Target,
    /// `metal` flags before the source, `-c` included (as Python's `MAC_METAL` after `xcrun -sdk <sdk> metal`), and
    /// `BRACKET_DEPTH` last.
    pub compile_flags: &'static [&'static str],
}

/// More nested brackets than the front end's default of 256 (`METAL_DEPTH` of `dmsh_build.py`, `DEPTH` of
/// `ios_metal.py`). A source within the default limit compiles to the same bytes with it, so the record does not name it.
pub const BRACKET_DEPTH: &str = "-fbracket-depth=1024";

/// The Mac convention: `metal -c -O2 -fmetal-math-mode=relaxed -fpreserve-invariance -fwrapv`, then `metallib` (RM 3.3).
/// Relaxed math keeps NaN and Inf: the shader code of the console relies on them (`0 x Inf`, the `isnan` guard of a
/// texture coordinate), and fast math may fold both away.
pub const MAC: TargetConv = TargetConv {
    target: Target::Mac,
    compile_flags: &[
        "-c",
        "-O2",
        "-fmetal-math-mode=relaxed",
        "-fpreserve-invariance",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

/// The Mac convention for fragment shaders: fast math without `-fpreserve-invariance`.
pub const MAC_FRAG: TargetConv = TargetConv {
    target: Target::Mac,
    compile_flags: &[
        "-c",
        "-O2",
        "-fmetal-math-mode=fast",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

/// The Mac convention for compute shaders: relaxed math (`NaN`/`Inf` kept) without `-fpreserve-invariance`.
pub const MAC_COMP: TargetConv = TargetConv {
    target: Target::Mac,
    compile_flags: &[
        "-c",
        "-O2",
        "-fmetal-math-mode=relaxed",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

/// The Mac convention for compute shaders lowered to Metal 3.0 native `atomic_float` (no `-fpreserve-invariance`).
pub const MAC_COMP_M3: TargetConv = TargetConv {
    target: Target::Mac,
    compile_flags: &[
        "-c",
        "-O2",
        "-std=metal3.0",
        "-fmetal-math-mode=relaxed",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

/// The iOS convention (`dm/ios/tools/ios_metal.py`): iOS 18, relaxed math (NaN and Inf kept), invariance, `-O2`.
pub const IOS: TargetConv = TargetConv {
    target: Target::Ios,
    compile_flags: &[
        "-c",
        "-O2",
        "-mios-version-min=18.0",
        "-fmetal-math-mode=relaxed",
        "-fpreserve-invariance",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

/// The iOS convention for compute shaders: relaxed math without `-fpreserve-invariance`.
pub const IOS_COMP: TargetConv = TargetConv {
    target: Target::Ios,
    compile_flags: &[
        "-c",
        "-O2",
        "-mios-version-min=18.0",
        "-fmetal-math-mode=relaxed",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

/// The iOS convention for compute shaders lowered to Metal 3.0 native `atomic_float` (no `-fpreserve-invariance`).
pub const IOS_COMP_M3: TargetConv = TargetConv {
    target: Target::Ios,
    compile_flags: &[
        "-c",
        "-O2",
        "-std=metal3.0",
        "-mios-version-min=18.0",
        "-fmetal-math-mode=relaxed",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

/// The iOS convention for fragment shaders: fast math without `-fpreserve-invariance`.
pub const IOS_FRAG: TargetConv = TargetConv {
    target: Target::Ios,
    compile_flags: &[
        "-c",
        "-O2",
        "-mios-version-min=18.0",
        "-fmetal-math-mode=fast",
        "-fwrapv",
        BRACKET_DEPTH,
    ],
};

impl TargetConv {
    /// Returns the stage-specific compile convention (`MAC_FRAG`/`IOS_FRAG` for `"ps"`,
    /// `MAC_COMP`/`IOS_COMP` for `"cs"` and `"ts"`, `*self` otherwise).
    pub fn for_stage(&self, stage: &str) -> TargetConv {
        match stage {
            "ps" => match self.target {
                Target::Mac => MAC_FRAG,
                Target::Ios => IOS_FRAG,
                _ => *self,
            },
            "cs" | "ts" => match self.target {
                Target::Mac => MAC_COMP,
                Target::Ios => IOS_COMP,
                _ => *self,
            },
            _ => *self,
        }
    }

    /// Returns the compile convention taking source-level Metal 3.0 requirements into account.
    pub fn for_stage_src(&self, stage: &str, src: &str) -> TargetConv {
        if stage != "ps" && src.contains("atomic_float") {
            match self.target {
                Target::Mac => MAC_COMP_M3,
                Target::Ios => IOS_COMP_M3,
                _ => *self,
            }
        } else {
            self.for_stage(stage)
        }
    }

    /// The record string, byte-equal to Python's `MAC_RECORD` (`dmsh_build.py`): it is part of the reflection
    /// JSON (`chain_metal`) and of the Metal cache identity. It does not name `BRACKET_DEPTH`.
    pub fn record(&self) -> String {
        let sdk = self.target.sdk();
        let flags: Vec<&str> = self
            .compile_flags
            .iter()
            .copied()
            .filter(|f| *f != BRACKET_DEPTH)
            .collect();
        format!(
            "xcrun -sdk {sdk} metal {}; xcrun -sdk {sdk} metallib",
            flags.join(" ")
        )
    }

    /// The flags for building the precompiled header: the compile flags without `-c` (as `dmsh_pch.make`).
    pub fn pch_flags(&self) -> Vec<&'static str> {
        self.compile_flags
            .iter()
            .copied()
            .filter(|f| *f != "-c")
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mac_record_matches_python() {
        assert_eq!(
            MAC.record(),
            "xcrun -sdk macosx metal -c -O2 -fmetal-math-mode=relaxed -fpreserve-invariance -fwrapv; xcrun -sdk macosx metallib"
        );
        assert_eq!(
            MAC.pch_flags(),
            [
                "-O2",
                "-fmetal-math-mode=relaxed",
                "-fpreserve-invariance",
                "-fwrapv",
                "-fbracket-depth=1024"
            ]
        );
        assert_eq!(
            IOS.record(),
            "xcrun -sdk iphoneos metal -c -O2 -mios-version-min=18.0 -fmetal-math-mode=relaxed -fpreserve-invariance -fwrapv; xcrun -sdk iphoneos metallib"
        );
    }

    #[test]
    fn both_targets_keep_nan_and_inf() {
        for conv in [&MAC, &IOS] {
            assert!(conv.compile_flags.contains(&"-fmetal-math-mode=relaxed"));
            assert!(conv.pch_flags().contains(&"-fmetal-math-mode=relaxed"));
        }
    }

    #[test]
    fn both_targets_wrap_signed_overflow() {
        for conv in [&MAC, &IOS] {
            assert!(conv.compile_flags.contains(&"-fwrapv"));
            assert!(conv.pch_flags().contains(&"-fwrapv"));
            assert!(conv.record().split([' ', ';']).any(|f| f == "-fwrapv"));
        }
    }

    #[test]
    fn fragment_and_compute_stages_drop_invariance_while_geometry_stages_keep_it() {
        let ps = MAC.for_stage("ps");
        assert!(ps.compile_flags.contains(&"-fmetal-math-mode=fast"));
        assert!(!ps.compile_flags.contains(&"-fpreserve-invariance"));
        assert!(ps.compile_flags.contains(&"-fwrapv"));

        for st in ["cs", "ts"] {
            let conv = MAC.for_stage(st);
            assert_eq!(conv, MAC_COMP);
            assert!(conv.compile_flags.contains(&"-fmetal-math-mode=relaxed"));
            assert!(!conv.compile_flags.contains(&"-fpreserve-invariance"));
            assert!(conv.compile_flags.contains(&"-fwrapv"));
            assert_eq!(IOS.for_stage(st), IOS_COMP);
        }

        for st in ["vs", "ms"] {
            let conv = MAC.for_stage(st);
            assert_eq!(conv, MAC);
            assert!(conv.compile_flags.contains(&"-fmetal-math-mode=relaxed"));
            assert!(conv.compile_flags.contains(&"-fpreserve-invariance"));
        }
    }

    #[test]
    fn compute_with_atomic_float_uses_metal3() {
        assert_eq!(MAC.for_stage_src("cs", "device atomic_float*"), MAC_COMP_M3);
        assert!(!MAC_COMP_M3.compile_flags.contains(&"-fpreserve-invariance"));
        assert_eq!(MAC.for_stage_src("cs", "device atomic_uint*"), MAC_COMP);
        assert_eq!(IOS.for_stage_src("cs", "device atomic_float*"), IOS_COMP_M3);
        assert!(!IOS_COMP_M3.compile_flags.contains(&"-fpreserve-invariance"));
        assert_eq!(IOS.for_stage_src("cs", "device atomic_uint*"), IOS_COMP);
        assert_eq!(MAC.for_stage_src("ps", "device atomic_float*"), MAC_FRAG);
    }
}
