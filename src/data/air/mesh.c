// The Mesh instruction constructors have internal linkage.
#include <stdlib.h>
#include <tile_word.h>
#include <air_emit_kernels.c>
#include "mesh.h"

air_fn_t* ccctok_air_open(void) {return calloc(1,sizeof(air_fn_t));}
void ccctok_air_close(air_fn_t* p) {free(p);}
