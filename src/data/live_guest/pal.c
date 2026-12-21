/* PAL display and audio capture from an original, self-contained program.
 * No ROM or host graphics routines. The program uses the first VIC bank,
 * $0400 attribute screen and a $2000 bitmap. It uses no ROM or CIA calls.
 * External cycle engines from floooh/chips, pinned in the Makefile.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#define CHIPS_IMPL
#include "chips_common.h"
#include "m6502.h"
#include "m6569.h"
#include "m6581.h"

enum { WIDTH=320, HEIGHT=200, CYCLES=63*312, CLOCK=985248, DIVISOR=24,
       SAMPLES=CYCLES/DIVISOR, SNAPSHOT=7+1+256+25 };

typedef struct {
    m6502_t cpu;
    m6569_t vic;
    m6581_t sid;
    uint64_t pins;
    uint8_t memory[65536], colors[1024], sid_regs[25];
    uint8_t fb[M6569_FRAMEBUFFER_SIZE_BYTES];
} Machine;

static uint16_t fetch(uint16_t address,void *ctx){
    Machine *m=ctx;
    return ((uint16_t)m->colors[address&1023]<<8) | m->memory[address&16383];
}

Machine *pal_load(const uint8_t *program, int length){
    Machine *m=calloc(1,sizeof(*m));
    unsigned address=program[0]+256u*program[1];
    for(int i=2;i<length;++i)m->memory[(address+i-2)&65535]=program[i];
    m->memory[0xfffc]=0x10;
    m->memory[0xfffd]=0x08;
    m->pins=m6502_init(&m->cpu,&(m6502_desc_t){0});
    m6569_init(&m->vic,&(m6569_desc_t){
        .framebuffer={.ptr=m->fb,.size=sizeof(m->fb)},
        .screen={.x=96,.y=60,.width=WIDTH,.height=HEIGHT},
        .fetch_cb=fetch,.user_data=m
    });
    m6581_init(&m->sid,&(m6581_desc_t){.tick_hz=CLOCK,.sound_hz=CLOCK/DIVISOR,.magnitude=1.0f});
    return m;
}

void pal_close(Machine *machine){free(machine);}

int pal_tick(Machine *m, uint32_t *surface, float *pcm, uint8_t *state){
    int count=0;
    for(int i=0;i<CYCLES;++i){
        uint64_t pins=m6502_tick(&m->cpu,m->pins);
        uint16_t addr=M6502_GET_ADDR(pins);
        pins &= ~(M6502_IRQ|M6502_NMI|M6502_RDY|M6510_AEC);
        uint64_t vic=pins&M6502_PIN_MASK,sid=vic;
        uint8_t value=M6502_GET_DATA(pins);
        if (addr>=0xd000 && addr<0xd400) {
            vic|=M6569_CS;
        } else if (addr>=0xd400 && addr<0xd800) {
            sid|=M6581_CS;
            if (!(pins&M6502_RW) && (addr&31)<25) m->sid_regs[addr&31]=value;
        } else {
            uint8_t *byte=addr>=0xd800 && addr<0xdc00 ? &m->colors[addr&1023] : &m->memory[addr];
            if(pins&M6502_RW){ M6502_SET_DATA(pins,*byte); }
            else *byte=value;
        }
        sid=m6581_tick(&m->sid,sid);
        if (sid&M6581_SAMPLE) pcm[count++]=m->sid.sample;
        if ((sid&(M6581_CS|M6581_RW))==(M6581_CS|M6581_RW)) pins=M6502_COPY_DATA(pins,sid);
        vic=m6569_tick(&m->vic,vic);
        pins|=vic&(M6502_IRQ|M6502_RDY|M6510_AEC);
        if ((vic&(M6569_CS|M6569_RW))==(M6569_CS|M6569_RW)) pins=M6502_COPY_DATA(pins,vic);
        m->pins=pins;
        /* Snapshot in the middle of the active JSR if one is in flight. */
        if (i==63*272){
            uint8_t file[8]={m->cpu.PC,m->cpu.PC>>8,m->cpu.A,m->cpu.X,m->cpu.Y,m->cpu.S,m->cpu.P,m->memory[0xfb]};
            memcpy(state,file,8);
            memcpy(state+8,m->memory+256,256);
            memcpy(state+264,m->sid_regs,25);
        }
    }
    const uint32_t *palette=m6569_palette().ptr;
    for(int y=0;y<HEIGHT;++y)for(int x=0;x<WIDTH;++x)
        surface[(HEIGHT-1-y)*WIDTH+x]=palette[m->fb[y*M6569_FRAMEBUFFER_WIDTH+x]&15];
    return count;
}
