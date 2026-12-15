//! SPIR-V 1.5 (Vulkan 1.2) binary constants, opcodes, decorations, and GLSL.std.450 instruction IDs.
#![allow(dead_code)]

pub(super) const MAGIC: u32 = 0x0723_0203;
pub(super) const VERSION_1_5: u32 = 0x0001_0500;
pub(super) const GENERATOR_ID: u32 = 0x4E58_0001;
pub(super) const GLSL_STD_450: &str = "GLSL.std.450";

// ---- Opcodes ----
pub(super) const OP_NOP: u16 = 0;
pub(super) const OP_UNDEF: u16 = 1;
pub(super) const OP_NAME: u16 = 5;
pub(super) const OP_MEMBER_NAME: u16 = 6;
pub(super) const OP_EXT_INST_IMPORT: u16 = 11;
pub(super) const OP_EXT_INST: u16 = 12;
pub(super) const OP_MEMORY_MODEL: u16 = 14;
pub(super) const OP_ENTRY_POINT: u16 = 15;
pub(super) const OP_EXECUTION_MODE: u16 = 16;
pub(super) const OP_CAPABILITY: u16 = 17;

pub(super) const OP_TYPE_VOID: u16 = 19;
pub(super) const OP_TYPE_BOOL: u16 = 20;
pub(super) const OP_TYPE_INT: u16 = 21;
pub(super) const OP_TYPE_FLOAT: u16 = 22;
pub(super) const OP_TYPE_VECTOR: u16 = 23;
pub(super) const OP_TYPE_IMAGE: u16 = 25;
pub(super) const OP_TYPE_SAMPLER: u16 = 26;
pub(super) const OP_TYPE_SAMPLED_IMAGE: u16 = 27;
pub(super) const OP_TYPE_ARRAY: u16 = 28;
pub(super) const OP_TYPE_RUNTIME_ARRAY: u16 = 29;
pub(super) const OP_TYPE_STRUCT: u16 = 30;
pub(super) const OP_TYPE_POINTER: u16 = 32;
pub(super) const OP_TYPE_FUNCTION: u16 = 33;

pub(super) const OP_CONSTANT_TRUE: u16 = 41;
pub(super) const OP_CONSTANT_FALSE: u16 = 42;
pub(super) const OP_CONSTANT: u16 = 43;
pub(super) const OP_CONSTANT_COMPOSITE: u16 = 44;
pub(super) const OP_CONSTANT_NULL: u16 = 46;

pub(super) const OP_FUNCTION: u16 = 54;
pub(super) const OP_FUNCTION_PARAMETER: u16 = 55;
pub(super) const OP_FUNCTION_END: u16 = 56;
pub(super) const OP_FUNCTION_CALL: u16 = 57;

pub(super) const OP_VARIABLE: u16 = 59;
pub(super) const OP_LOAD: u16 = 61;
pub(super) const OP_STORE: u16 = 62;
pub(super) const OP_ACCESS_CHAIN: u16 = 65;

pub(super) const OP_DECORATE: u16 = 71;
pub(super) const OP_MEMBER_DECORATE: u16 = 72;

pub(super) const OP_VECTOR_EXTRACT_DYNAMIC: u16 = 77;
pub(super) const OP_VECTOR_INSERT_DYNAMIC: u16 = 78;
pub(super) const OP_VECTOR_SHUFFLE: u16 = 79;
pub(super) const OP_COMPOSITE_CONSTRUCT: u16 = 80;
pub(super) const OP_COMPOSITE_EXTRACT: u16 = 81;
pub(super) const OP_COMPOSITE_INSERT: u16 = 82;

pub(super) const OP_SAMPLED_IMAGE: u16 = 86;
pub(super) const OP_IMAGE_SAMPLE_IMPLICIT_LOD: u16 = 87;
pub(super) const OP_IMAGE_SAMPLE_EXPLICIT_LOD: u16 = 88;
pub(super) const OP_IMAGE_SAMPLE_DREF_IMPLICIT_LOD: u16 = 89;
pub(super) const OP_IMAGE_SAMPLE_DREF_EXPLICIT_LOD: u16 = 90;
pub(super) const OP_IMAGE_FETCH: u16 = 95;
pub(super) const OP_IMAGE_GATHER: u16 = 96;
pub(super) const OP_IMAGE_DREF_GATHER: u16 = 97;
pub(super) const OP_IMAGE_READ: u16 = 98;
pub(super) const OP_IMAGE_WRITE: u16 = 99;
pub(super) const OP_IMAGE: u16 = 100;
pub(super) const OP_IMAGE_QUERY_SIZE_LOD: u16 = 103;
pub(super) const OP_IMAGE_QUERY_SIZE: u16 = 104;
pub(super) const OP_IMAGE_QUERY_LOD: u16 = 105;
pub(super) const OP_IMAGE_QUERY_LEVELS: u16 = 106;
pub(super) const OP_IMAGE_QUERY_SAMPLES: u16 = 107;

pub(super) const OP_CONVERT_F_TO_U: u16 = 109;
pub(super) const OP_CONVERT_F_TO_S: u16 = 110;
pub(super) const OP_CONVERT_S_TO_F: u16 = 111;
pub(super) const OP_CONVERT_U_TO_F: u16 = 112;
pub(super) const OP_BITCAST: u16 = 124;

pub(super) const OP_S_NEGATE: u16 = 126;
pub(super) const OP_F_NEGATE: u16 = 127;
pub(super) const OP_I_ADD: u16 = 128;
pub(super) const OP_F_ADD: u16 = 129;
pub(super) const OP_I_SUB: u16 = 130;
pub(super) const OP_F_SUB: u16 = 131;
pub(super) const OP_I_MUL: u16 = 132;
pub(super) const OP_F_MUL: u16 = 133;
pub(super) const OP_U_DIV: u16 = 134;
pub(super) const OP_S_DIV: u16 = 135;
pub(super) const OP_F_DIV: u16 = 136;
pub(super) const OP_F_REM: u16 = 140;
pub(super) const OP_U_MUL_EXTENDED: u16 = 151;
pub(super) const OP_S_MUL_EXTENDED: u16 = 152;

pub(super) const OP_IS_NAN: u16 = 156;
pub(super) const OP_ANY: u16 = 154;
pub(super) const OP_ALL: u16 = 155;
pub(super) const OP_LOGICAL_EQUAL: u16 = 164;
pub(super) const OP_LOGICAL_NOT_EQUAL: u16 = 165;
pub(super) const OP_LOGICAL_OR: u16 = 166;
pub(super) const OP_LOGICAL_AND: u16 = 167;
pub(super) const OP_LOGICAL_NOT: u16 = 168;
pub(super) const OP_SELECT: u16 = 169;

pub(super) const OP_I_EQUAL: u16 = 170;
pub(super) const OP_I_NOT_EQUAL: u16 = 171;
pub(super) const OP_U_GREATER_THAN: u16 = 172;
pub(super) const OP_S_GREATER_THAN: u16 = 173;
pub(super) const OP_U_GREATER_THAN_EQUAL: u16 = 174;
pub(super) const OP_S_GREATER_THAN_EQUAL: u16 = 175;
pub(super) const OP_U_LESS_THAN: u16 = 176;
pub(super) const OP_S_LESS_THAN: u16 = 177;
pub(super) const OP_U_LESS_THAN_EQUAL: u16 = 178;
pub(super) const OP_S_LESS_THAN_EQUAL: u16 = 179;

pub(super) const OP_F_ORD_EQUAL: u16 = 180;
pub(super) const OP_F_UNORD_NOT_EQUAL: u16 = 183;
pub(super) const OP_F_ORD_LESS_THAN: u16 = 184;
pub(super) const OP_F_ORD_GREATER_THAN: u16 = 186;
pub(super) const OP_F_ORD_LESS_THAN_EQUAL: u16 = 188;
pub(super) const OP_F_ORD_GREATER_THAN_EQUAL: u16 = 190;

pub(super) const OP_SHIFT_RIGHT_LOGICAL: u16 = 194;
pub(super) const OP_SHIFT_RIGHT_ARITHMETIC: u16 = 195;
pub(super) const OP_SHIFT_LEFT_LOGICAL: u16 = 196;
pub(super) const OP_BITWISE_OR: u16 = 197;
pub(super) const OP_BITWISE_XOR: u16 = 198;
pub(super) const OP_BITWISE_AND: u16 = 199;
pub(super) const OP_NOT: u16 = 200;
pub(super) const OP_BIT_FIELD_INSERT: u16 = 201;
pub(super) const OP_BIT_FIELD_S_EXTRACT: u16 = 202;
pub(super) const OP_BIT_FIELD_U_EXTRACT: u16 = 203;
pub(super) const OP_BIT_REVERSE: u16 = 204;
pub(super) const OP_BIT_COUNT: u16 = 205;

pub(super) const OP_DPDX: u16 = 207;
pub(super) const OP_DPDY: u16 = 208;

pub(super) const OP_CONTROL_BARRIER: u16 = 224;
pub(super) const OP_MEMORY_BARRIER: u16 = 225;
pub(super) const OP_ATOMIC_EXCHANGE: u16 = 229;
pub(super) const OP_ATOMIC_COMPARE_EXCHANGE: u16 = 230;
pub(super) const OP_ATOMIC_I_ADD: u16 = 234;
pub(super) const OP_ATOMIC_S_MIN: u16 = 236;
pub(super) const OP_ATOMIC_U_MIN: u16 = 237;
pub(super) const OP_ATOMIC_S_MAX: u16 = 238;
pub(super) const OP_ATOMIC_U_MAX: u16 = 239;
pub(super) const OP_ATOMIC_AND: u16 = 240;
pub(super) const OP_ATOMIC_OR: u16 = 241;
pub(super) const OP_ATOMIC_XOR: u16 = 242;
pub(super) const OP_IMAGE_TEXEL_POINTER: u16 = 60;

pub(super) const OP_LOOP_MERGE: u16 = 246;
pub(super) const OP_SELECTION_MERGE: u16 = 247;
pub(super) const OP_LABEL: u16 = 248;
pub(super) const OP_BRANCH: u16 = 249;
pub(super) const OP_BRANCH_CONDITIONAL: u16 = 250;
pub(super) const OP_KILL: u16 = 252;
pub(super) const OP_EMIT_VERTEX: u16 = 218;
pub(super) const OP_END_PRIMITIVE: u16 = 219;
pub(super) const OP_RETURN: u16 = 253;
pub(super) const OP_RETURN_VALUE: u16 = 254;
pub(super) const OP_UNREACHABLE: u16 = 255;

pub(super) const OP_GROUP_NON_UNIFORM_ALL: u16 = 334;
pub(super) const OP_GROUP_NON_UNIFORM_ANY: u16 = 335;
pub(super) const OP_GROUP_NON_UNIFORM_ALL_EQUAL: u16 = 336;
pub(super) const OP_GROUP_NON_UNIFORM_BALLOT: u16 = 339;
pub(super) const OP_GROUP_NON_UNIFORM_SHUFFLE: u16 = 345;
pub(super) const OP_GROUP_NON_UNIFORM_SHUFFLE_XOR: u16 = 346;
pub(super) const OP_GROUP_NON_UNIFORM_SHUFFLE_UP: u16 = 347;
pub(super) const OP_GROUP_NON_UNIFORM_SHUFFLE_DOWN: u16 = 348;

// ---- Capabilities ----
pub(super) const CAP_MATRIX: u32 = 0;
pub(super) const CAP_SHADER: u32 = 1;
pub(super) const CAP_GEOMETRY: u32 = 2;
pub(super) const CAP_IMAGE_GATHER_EXTENDED: u32 = 25;
pub(super) const CAP_CLIP_DISTANCE: u32 = 32;
pub(super) const CAP_IMAGE_CUBE_ARRAY: u32 = 34;
pub(super) const CAP_SAMPLE_RATE_SHADING: u32 = 35;
pub(super) const CAP_SAMPLED_1D: u32 = 42;
pub(super) const CAP_IMAGE_1D: u32 = 43;
pub(super) const CAP_SAMPLED_CUBE_ARRAY: u32 = 45;
pub(super) const CAP_SAMPLED_BUFFER: u32 = 46;
pub(super) const CAP_IMAGE_BUFFER: u32 = 47;
pub(super) const CAP_IMAGE_QUERY: u32 = 50;
pub(super) const CAP_DERIVATIVE_CONTROL: u32 = 51;
pub(super) const CAP_STORAGE_IMAGE_READ_WITHOUT_FORMAT: u32 = 55;
pub(super) const CAP_STORAGE_IMAGE_WRITE_WITHOUT_FORMAT: u32 = 56;
pub(super) const CAP_MULTI_VIEWPORT: u32 = 57;
pub(super) const CAP_GROUP_NON_UNIFORM: u32 = 61;
pub(super) const CAP_GROUP_NON_UNIFORM_VOTE: u32 = 62;
pub(super) const CAP_GROUP_NON_UNIFORM_BALLOT: u32 = 64;
pub(super) const CAP_GROUP_NON_UNIFORM_SHUFFLE: u32 = 65;
pub(super) const CAP_GROUP_NON_UNIFORM_SHUFFLE_RELATIVE: u32 = 66;
pub(super) const CAP_SHADER_LAYER: u32 = 69;
pub(super) const CAP_SHADER_VIEWPORT_INDEX: u32 = 70;
pub(super) const CAP_DRAW_PARAMETERS: u32 = 4427;

// ---- Memory / Execution ----
pub(super) const ADDR_LOGICAL: u32 = 0;
pub(super) const MEM_GLSL450: u32 = 1;
pub(super) const EXEC_VERTEX: u32 = 0;
pub(super) const EXEC_GEOMETRY: u32 = 3;
pub(super) const EXEC_FRAGMENT: u32 = 4;
pub(super) const EXEC_GLCOMPUTE: u32 = 5;

pub(super) const MODE_INVOCATIONS: u32 = 0;
pub(super) const MODE_ORIGIN_UPPER_LEFT: u32 = 7;
pub(super) const MODE_EARLY_FRAGMENT_TESTS: u32 = 9;
pub(super) const MODE_DEPTH_REPLACING: u32 = 12;
pub(super) const MODE_LOCAL_SIZE: u32 = 17;
pub(super) const MODE_INPUT_POINTS: u32 = 19;
pub(super) const MODE_INPUT_LINES: u32 = 20;
pub(super) const MODE_INPUT_LINES_ADJACENCY: u32 = 21;
pub(super) const MODE_TRIANGLES: u32 = 22;
pub(super) const MODE_INPUT_TRIANGLES_ADJACENCY: u32 = 23;
pub(super) const MODE_OUTPUT_VERTICES: u32 = 26;
pub(super) const MODE_OUTPUT_POINTS: u32 = 27;
pub(super) const MODE_OUTPUT_LINE_STRIP: u32 = 28;
pub(super) const MODE_OUTPUT_TRIANGLE_STRIP: u32 = 29;

// ---- Storage Classes ----
pub(super) const SC_UNIFORM_CONSTANT: u32 = 0;
pub(super) const SC_INPUT: u32 = 1;
pub(super) const SC_UNIFORM: u32 = 2;
pub(super) const SC_OUTPUT: u32 = 3;
pub(super) const SC_WORKGROUP: u32 = 4;
pub(super) const SC_PRIVATE: u32 = 6;
pub(super) const SC_FUNCTION: u32 = 7;
pub(super) const SC_PUSH_CONSTANT: u32 = 9;
pub(super) const SC_IMAGE: u32 = 11;
pub(super) const SC_STORAGE_BUFFER: u32 = 12;

// ---- Decorations ----
pub(super) const DEC_BLOCK: u32 = 2;
pub(super) const DEC_ARRAY_STRIDE: u32 = 6;
pub(super) const DEC_BUILTIN: u32 = 11;
pub(super) const DEC_NO_PERSPECTIVE: u32 = 13;
pub(super) const DEC_FLAT: u32 = 14;
pub(super) const DEC_NON_WRITABLE: u32 = 24;
pub(super) const DEC_LOCATION: u32 = 30;
pub(super) const DEC_COMPONENT: u32 = 31;
pub(super) const DEC_INDEX: u32 = 32;
pub(super) const DEC_BINDING: u32 = 33;
pub(super) const DEC_DESCRIPTOR_SET: u32 = 34;
pub(super) const DEC_OFFSET: u32 = 35;

// ---- BuiltIns ----
pub(super) const BI_POSITION: u32 = 0;
pub(super) const BI_POINT_SIZE: u32 = 1;
pub(super) const BI_CLIP_DISTANCE: u32 = 3;
pub(super) const BI_PRIMITIVE_ID: u32 = 7;
pub(super) const BI_INVOCATION_ID: u32 = 8;
pub(super) const BI_LAYER: u32 = 9;
pub(super) const BI_VIEWPORT_INDEX: u32 = 10;
pub(super) const BI_FRAG_COORD: u32 = 15;
pub(super) const BI_POINT_COORD: u32 = 16;
pub(super) const BI_FRONT_FACING: u32 = 17;
pub(super) const BI_SAMPLE_ID: u32 = 18;
pub(super) const BI_FRAG_DEPTH: u32 = 22;
pub(super) const BI_HELPER_INVOCATION: u32 = 23;
pub(super) const BI_WORKGROUP_ID: u32 = 26;
pub(super) const BI_LOCAL_INVOCATION_ID: u32 = 27;
pub(super) const BI_GLOBAL_INVOCATION_ID: u32 = 28;
pub(super) const BI_SUBGROUP_LOCAL_INVOCATION_ID: u32 = 41;
pub(super) const BI_VERTEX_INDEX: u32 = 42;
pub(super) const BI_INSTANCE_INDEX: u32 = 43;
pub(super) const BI_SUBGROUP_EQ_MASK: u32 = 4416;
pub(super) const BI_SUBGROUP_GE_MASK: u32 = 4417;
pub(super) const BI_SUBGROUP_GT_MASK: u32 = 4418;
pub(super) const BI_SUBGROUP_LE_MASK: u32 = 4419;
pub(super) const BI_SUBGROUP_LT_MASK: u32 = 4420;
pub(super) const BI_BASE_VERTEX: u32 = 4424;
pub(super) const BI_BASE_INSTANCE: u32 = 4425;
pub(super) const BI_DRAW_INDEX: u32 = 4426;

// ---- Dim ----
pub(super) const DIM_1D: u32 = 0;
pub(super) const DIM_2D: u32 = 1;
pub(super) const DIM_3D: u32 = 2;
pub(super) const DIM_CUBE: u32 = 3;
pub(super) const DIM_BUFFER: u32 = 5;

// ---- ImageOperands ----
pub(super) const IMG_OP_BIAS: u32 = 0x01;
pub(super) const IMG_OP_LOD: u32 = 0x02;
pub(super) const IMG_OP_GRAD: u32 = 0x04;
pub(super) const IMG_OP_CONST_OFFSET: u32 = 0x08;
pub(super) const IMG_OP_OFFSET: u32 = 0x10;
pub(super) const IMG_OP_CONST_OFFSETS: u32 = 0x20;
pub(super) const IMG_OP_SAMPLE: u32 = 0x40;

// ---- Scopes & Semantics ----
pub(super) const SCOPE_DEVICE: u32 = 1;
pub(super) const SCOPE_WORKGROUP: u32 = 2;
pub(super) const SCOPE_SUBGROUP: u32 = 3;

pub(super) const SEM_RELAXED: u32 = 0;
pub(super) const SEM_ACQUIRE_RELEASE: u32 = 0x8;
pub(super) const SEM_UNIFORM_MEMORY: u32 = 0x40;
pub(super) const SEM_WORKGROUP_MEMORY: u32 = 0x100;
pub(super) const SEM_IMAGE_MEMORY: u32 = 0x800;

// ---- GLSL.std.450 ----
pub(super) const GLSL_ROUND_EVEN: u32 = 2;
pub(super) const GLSL_TRUNC: u32 = 3;
pub(super) const GLSL_FABS: u32 = 4;
pub(super) const GLSL_SABS: u32 = 5;
pub(super) const GLSL_FLOOR: u32 = 8;
pub(super) const GLSL_CEIL: u32 = 9;
pub(super) const GLSL_SIN: u32 = 13;
pub(super) const GLSL_COS: u32 = 14;
pub(super) const GLSL_EXP2: u32 = 29;
pub(super) const GLSL_LOG2: u32 = 30;
pub(super) const GLSL_SQRT: u32 = 31;
pub(super) const GLSL_INV_SQRT: u32 = 32;
pub(super) const GLSL_FMIN: u32 = 37;
pub(super) const GLSL_UMIN: u32 = 38;
pub(super) const GLSL_SMIN: u32 = 39;
pub(super) const GLSL_FMAX: u32 = 40;
pub(super) const GLSL_UMAX: u32 = 41;
pub(super) const GLSL_SMAX: u32 = 42;
pub(super) const GLSL_FCLAMP: u32 = 43;
pub(super) const GLSL_UCLAMP: u32 = 44;
pub(super) const GLSL_SCLAMP: u32 = 45;
pub(super) const GLSL_FMA: u32 = 50;
pub(super) const GLSL_PACK_HALF_2X16: u32 = 58;
pub(super) const GLSL_UNPACK_HALF_2X16: u32 = 62;
pub(super) const GLSL_FIND_I_LSB: u32 = 73;
pub(super) const GLSL_FIND_S_MSB: u32 = 74;
pub(super) const GLSL_FIND_U_MSB: u32 = 75;
