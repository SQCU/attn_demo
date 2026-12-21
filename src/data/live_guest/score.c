/* PC01. A timed command processor enclosing an actual one-tick IN01 guest.
 * Its only external port is a stream of dispatch states and device writes. */
#include "stage.c"

#ifdef SCORE_NATIVE
#define OUTPUT , int32_t *states, int8_t *outputs, uint8_t *stack
#else
#define OUTPUT
#define stack NULL
#endif
__attribute__((noinline))
int interpret_score(const unsigned char *bytes, uint64_t size OUTPUT) {
    if (size<25 || memcmp(bytes,"PC01",4) || (size-25)%6) return 2;
    uint32_t duration=u32(bytes+4);
    uint8_t in[17];
    memcpy(in,bytes+8,17);
    if (!duration || memcmp(in,"IN01",4) || u32(in+4)>15 || u16(in+8)!=1 ||
        (in[10]!=19 && in[10]!=23) || in[11]!=4 || u16(in+12)>3 ||
        in[14]!=12 || u16(in+15)>1) return 2;
    int presentation=0;
    uint64_t pc=25;
    for(uint32_t tick=0;tick<duration;++tick) {
        int32_t trace[6];
        int8_t values[16]={0};
        int last=-1;
        while(pc<size && u32(bytes+pc)==tick){
            int slot=bytes[pc+4]-16;
            int8_t value=(int8_t)bytes[pc+5];
            if(slot<=last) return 2;
            /* Signed writes and input triggers have distinct operands.
             * The remaining instructions select finite device registers. */
            switch(slot){
                case 0: case 1: if(value!=1)return 2;break;
                case 2: if(value!=-1 && value!=1)return 2;break;
                case 4: case 5: case 8: case 11:
                    if(value<1 || value>16)return 2;
                    break;
                case 6: if(value<1 || value>15)return 2;break;
                case 7: if(value<1 || value>12)return 2;break;
                case 3:case 9:case 10:case 12:case 13:case 14:case 15:
                    if(value<1 || value>8)return 2;
                    break;
                default:return 2;
            }
            values[slot]=value;
            last=slot;
            pc+=6;
        }
        if(dispatch_ticks(in,&presentation,values,1,trace,stack))return 2;
#ifdef SCORE_NATIVE
        if(stack)stack+=90;
        memcpy(states,trace,sizeof(trace));
        memcpy(outputs,values,sizeof(values));
        states+=6;
        outputs+=16;
#else
        fwrite(trace,1,sizeof(trace),stdout);
        fwrite(values,1,sizeof(values),stdout);
#endif
    }
    return pc!=size ? 2 : 0;
}
#ifndef SCORE_NATIVE
int main(void){return interpret_score(enclosure_bytecode,enclosure_size);}
#endif
