// Shared by the Metal argument encoder and the rank-word writer.
// Each record starts on a four-byte boundary. A record that straddles
// the logical end of a page fits entirely in the physical guard area.
#pragma once
#define CCC_PAGE_BYTES 16384u
#define CCC_RANK_BYTES (12u+16u*4u*6u)
#define CCC_PAGE_STEP (CCC_PAGE_BYTES-CCC_RANK_BYTES)
#define CCC_SLOT_ROWS 8192u
#define CCC_SLOT_PAGES ((CCC_SLOT_ROWS*CCC_RANK_BYTES+CCC_PAGE_STEP-1u)/CCC_PAGE_STEP)
