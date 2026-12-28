// Build-only ABI. Keep the compiler state opaque and compile Mesh as C.
// Each function pointer is initialized by the C compiler against Mesh's
// declaration. Air values are the emitter's (kind,index,type) triples.
#pragma once
#ifdef __cplusplus
#include <mesh_air_emitter.h>
namespace cca::air {
struct air_fn_t;
struct air_val_t {int kind,idx,ty;};
extern "C" air_fn_t* ccctok_air_open();
extern "C" void ccctok_air_close(air_fn_t*);
#define CELL(name) extern "C" const int ccc_##name; inline const int& name=ccc_##name
#define OP(t,name,sig) extern "C" t (*const ccc_##name)sig; inline auto& name=ccc_##name
#else
#define CELL(name) const int ccc_##name=name
#define OP(t,name,sig) t (*const ccc_##name)sig=name
#endif
CELL(TY_F16);
CELL(TY_GF16);
CELL(TY_GI8);
CELL(TY_GI16);
CELL(TY_GI32);
CELL(TY_GI64);
CELL(TY_I8);
CELL(TY_I16);
CELL(TY_I32);
CELL(TY_I64);
CELL(TY_P3I8);
CELL(TY_P3I16);
CELL(TY_P3I32);
CELL(TY_SM4160);
CELL(TY_P3SM4160);

OP(int,fn_bind_workspace,(air_fn_t*,void*,size_t,int));
OP(void,fn_init,(air_fn_t*,int,int,const int*,int,int));
OP(air_val_t,fn_add_global,(air_fn_t*,const char*,int,int,int,int));
OP(air_val_t,fn_arg,(const air_fn_t*,int));
OP(air_val_t,fn_const64,(air_fn_t*,int,uint64_t,int));
OP(air_val_t,fn_i32,(air_fn_t*,int32_t));
OP(air_val_t,fn_i1,(air_fn_t*,int));
OP(int,fn_new_block,(air_fn_t*));
OP(void,fn_enter_block,(air_fn_t*,int));
OP(int,fn_add_intr,(air_fn_t*,const char*,int,int,const int*));
OP(air_val_t,fn_binop,(air_fn_t*,int,air_val_t,air_val_t));
OP(air_val_t,fn_cast,(air_fn_t*,int,int,air_val_t));
OP(air_val_t,fn_cmp,(air_fn_t*,int,air_val_t,air_val_t));
OP(air_val_t,fn_select,(air_fn_t*,air_val_t,air_val_t,air_val_t));
OP(air_val_t,fn_gep,(air_fn_t*,int,air_val_t,air_val_t));
OP(air_val_t,fn_gep2,(air_fn_t*,int,int,air_val_t,air_val_t,air_val_t));
OP(air_val_t,fn_load,(air_fn_t*,int,air_val_t,int));
OP(void,fn_store,(air_fn_t*,air_val_t,air_val_t,int));
OP(air_val_t,emit_atomic_add_u32,(air_fn_t*,air_val_t,air_val_t,int32_t,int32_t));
OP(air_val_t,emit_atomic_or_u32,(air_fn_t*,air_val_t,air_val_t,int32_t,int32_t));
OP(void,fn_br,(air_fn_t*,int));
OP(void,fn_cond_br,(air_fn_t*,air_val_t,int,int));
OP(void,fn_ret,(air_fn_t*));
OP(air_val_t,fn_phi2,(air_fn_t*,int,air_val_t));
OP(void,fn_phi_patch_second,(air_fn_t*,air_val_t,int,air_val_t));
OP(air_val_t,fn_call,(air_fn_t*,int,const air_val_t*,int));
OP(int,serialize_air_module,(const air_fn_t*,const char*,uint8_t*,size_t,size_t*));
#undef OP
#undef CELL
#ifdef __cplusplus
} // namespace cca::air
#endif
