//! Public API types, reflection metadata, and Maxwell shader key hashing for the SPIR-V backend.

/// Version identifier of the SPIR-V backend.
pub const TRANSLATOR_ID: &str = "spv-1.0";

/// Options controlling Vulkan 1.2 SPIR-V emission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Entry point name in the emitted SPIR-V module (defaults to `"main"`).
    pub entry_point: String,
    /// Negate `gl_Position.y` before returning from a vertex shader.
    pub flip_y: bool,
    /// Remap OpenGL clip-space `z` from `[-w, w]` to Vulkan `[0, w]` in vertex shaders.
    pub remap_ndc_z: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            entry_point: "main".to_string(),
            flip_y: false,
            remap_ndc_z: false,
        }
    }
}

/// Shader stage supported by the SPIR-V backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stage {
    /// Vertex stage (`OpExecutionModel Vertex`).
    Vertex,
    /// Fragment stage (`OpExecutionModel Fragment`).
    Fragment,
    /// Compute stage (`OpExecutionModel GLCompute`).
    Compute,
    /// Geometry stage (`OpExecutionModel Geometry`).
    Geometry,
}

impl Stage {
    /// Short stage tag (`"vs"`, `"ps"`, `"cs"`, `"gs"`).
    pub const fn as_str(self) -> &'static str {
        match self {
            Stage::Vertex => "vs",
            Stage::Fragment => "ps",
            Stage::Compute => "cs",
            Stage::Geometry => "gs",
        }
    }

    pub(super) const fn execution_model(self) -> u32 {
        match self {
            Stage::Vertex => super::consts::EXEC_VERTEX,
            Stage::Fragment => super::consts::EXEC_FRAGMENT,
            Stage::Compute => super::consts::EXEC_GLCOMPUTE,
            Stage::Geometry => super::consts::EXEC_GEOMETRY,
        }
    }
}

/// Vulkan descriptor kind for a reflected resource binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DescriptorKind {
    /// Uniform buffer (`StorageClass::Uniform`).
    UniformBuffer,
    /// Storage buffer (`StorageClass::StorageBuffer`).
    StorageBuffer,
    /// Sampled texture (`OpTypeImage` with `Sampled = 1`).
    SampledImage,
    /// Separate sampler (`OpTypeSampler`).
    Sampler,
    /// Combined texture + sampler (`OpTypeSampledImage`).
    CombinedImageSampler,
    /// Storage image (`OpTypeImage` with `Sampled = 2`).
    StorageImage,
}

/// One descriptor binding used by the translated SPIR-V module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DescriptorBinding {
    /// Vulkan descriptor set index.
    pub set: u32,
    /// Vulkan binding index within the set.
    pub binding: u32,
    /// Descriptor kind.
    pub kind: DescriptorKind,
    /// Descriptor count (`1` for non-arrays).
    pub count: u32,
    /// Original NVN / Maxwell constant buffer bank or slot, if applicable.
    pub nvn_slot: Option<i32>,
    /// The slot of the separate sampler (`nvnCommandBufferBindSeparateSampler`) that a texture binding
    /// samples with, when the handle of the texture names one.
    pub sampler_slot: Option<i32>,
    /// Whether a storage buffer or storage image is written by the shader.
    pub writable: bool,
    /// Byte size for uniform/storage buffers (`0` if runtime-sized).
    pub size_bytes: u32,
    /// Source resource name.
    pub name: String,
}

/// A push-constant range declared in the SPIR-V module.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PushConstantRange {
    /// Byte offset within the push-constant block.
    pub offset: u32,
    /// Byte size of the range.
    pub size: u32,
    /// Semantic name.
    pub name: String,
}

/// Scalar element type for stage I/O reflection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ScalarType {
    /// 32-bit IEEE float.
    Float32,
    /// 32-bit signed integer.
    Int32,
    /// 32-bit unsigned integer.
    Uint32,
    /// Boolean.
    Bool,
}

/// Vector/scalar type for a stage input or output variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct IoType {
    /// Scalar element type.
    pub scalar: ScalarType,
    /// Component count (`1..=4`).
    pub components: u8,
}

/// A user-defined (`Location`-decorated) stage input or output.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageIo {
    /// Shader `Location` decoration.
    pub location: u32,
    /// Starting `Component` decoration (`0..=3`).
    pub component: u32,
    /// Scalar or vector type.
    pub ty: IoType,
    /// SPIR-V debug variable name.
    pub name: String,
}

/// Static reflection metadata extracted during SPIR-V emission.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reflection {
    /// Descriptor bindings in `(set, binding)` order.
    pub bindings: Vec<DescriptorBinding>,
    /// Push-constant ranges declared by the shader.
    pub push_constants: Vec<PushConstantRange>,
    /// User-defined stage inputs (`Location`-decorated).
    pub inputs: Vec<StageIo>,
    /// User-defined stage outputs (`Location`-decorated).
    pub outputs: Vec<StageIo>,
    /// Compute workgroup local size `[x, y, z]`, or `None` for graphics stages.
    pub local_size: Option<[u32; 3]>,
    /// Fragment shader: whether `OpKill` is emitted.
    pub uses_discard: bool,
    /// Fragment shader: whether `EarlyFragmentTests` is enabled.
    pub early_fragment_tests: bool,
    /// Built-in inputs read (canonical SPIR-V `BuiltIn` names).
    pub builtin_inputs: Vec<String>,
    /// Built-in outputs written (canonical SPIR-V `BuiltIn` names).
    pub builtin_outputs: Vec<String>,
}

/// Result of translating one Maxwell/Ampere shader to Vulkan 1.2 SPIR-V.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Translated {
    /// Original `job.key` (canonical 16 lower-case hex Maxwell shader key).
    pub key: String,
    /// Raw 8-byte Maxwell shader hash (`sha256(control_key_bytes || code)[..8]`).
    pub hash: [u8; 8],
    /// Shader stage.
    pub stage: Stage,
    /// Entry point name in the SPIR-V module.
    pub entry_point: String,
    /// Vulkan 1.2 SPIR-V words (little-endian `u32` words starting with `0x0723_0203`).
    pub words: Vec<u32>,
    /// Static reflection metadata.
    pub reflection: Reflection,
}

impl Translated {
    /// Encode `words` as little-endian SPIR-V bytes (`words.len() * 4`).
    pub fn bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

/// Reason a shader failed translation to SPIR-V.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failure {
    /// Coarse failure category (`"translation failed"`, `"not ported"`).
    pub reason: String,
    /// Detailed error message.
    pub detail: String,
}

impl Failure {
    /// Construct a failure from a reason and detail string.
    pub fn new(reason: &str, detail: impl Into<String>) -> Failure {
        Failure {
            reason: reason.to_string(),
            detail: detail.into(),
        }
    }

    pub(super) fn from_err(e: String) -> Failure {
        if e.starts_with("unported:") {
            Failure::new("not ported", e)
        } else {
            Failure::new("translation failed", e)
        }
    }
}

/// Parse a 16-hex-char Maxwell shader key into its raw 8-byte hash (`nxb_model::ShaderKey::bytes()`).
pub fn parse_key(key: &str) -> Option<[u8; 8]> {
    nxb_model::ShaderKey::parse(key).ok().map(|k| k.bytes())
}

/// Compute the 8-byte hash for `job.key` (parsed hex if valid 16 lower-case hex chars, otherwise `sha256(key)[..8]`).
pub fn key_hash(key: &str) -> [u8; 8] {
    if let Some(h) = parse_key(key) {
        return h;
    }
    let digest = nxb_model::sha256(key.as_bytes());
    let mut out = [0u8; 8];
    out.copy_from_slice(&digest.as_bytes()[..8]);
    out
}
