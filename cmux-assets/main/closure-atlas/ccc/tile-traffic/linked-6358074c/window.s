.text
.p2align 2
_tile_window:
ldur	d18, [x27, #-0x8]
scvtf	d20, d18
add	x28, x28, #0x28
lsl	x30, x8, #2
ldr	d18, [x28, x30]
sshll.2d	v18, v18, #0x0
scvtf.2d	v18, v18
fmla.2d	v2, v18, v20[0]
ldr	d18, [x28, x19]
sshll.2d	v18, v18, #0x0
scvtf.2d	v18, v18
fmla.2d	v4, v18, v20[0]
ldr	d18, [x28, x20]
sshll.2d	v18, v18, #0x0
scvtf.2d	v18, v18
ldr	d19, [x28, x21]
fmla.2d	v6, v18, v20[0]
sshll.2d	v18, v19, #0x0
scvtf.2d	v18, v18
fmla.2d	v7, v18, v20[0]
ldr	d18, [x28, x23]
sshll.2d	v18, v18, #0x0
scvtf.2d	v18, v18
fmla.2d	v16, v18, v20[0]
ldr	d18, [x28, x24]
sshll.2d	v18, v18, #0x0
scvtf.2d	v18, v18
fmla.2d	v17, v18, v20[0]
ldr	d18, [x28, x25]
sshll.2d	v18, v18, #0x0
scvtf.2d	v18, v18
fmla.2d	v5, v18, v20[0]
ldr	d18, [x28, x26]
sshll.2d	v18, v18, #0x0
scvtf.2d	v21, v18
mov.16b	v18, v4
mov.16b	v19, v6
fmla.2d	v3, v21, v20[0]
mov.16b	v20, v7
mov.16b	v21, v16
mov.16b	v22, v17
mov.16b	v23, v5
