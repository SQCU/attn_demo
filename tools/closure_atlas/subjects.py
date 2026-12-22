"""Half-open field addresses for the two subjects in each performance."""
from typing import NamedTuple
from src.data.header import Beam

WIDTH,HEIGHT,FPS,FRAMES,HZ = 512,320,50,144,48000
STEP = HZ//FPS
STILL = 27
RGB = WIDTH*HEIGHT*3
PCM = STEP*2*2
SELECTIONS = ("full","a","b")


def source_files(folder):
    """The atlas acquisition contract, including the raw fields without headers."""
    short = folder/"bytes/short"
    llvm = folder/"bytes/llvm"
    image = dict(height=HEIGHT,width=WIDTH)
    audio = dict(channels=2,bits=16,rate=HZ)
    yield short/"source.txt","text",{}
    yield short/"image.rgb","image",image
    yield short/"short.pcm","pcm",audio
    yield folder/"01/full.wav","wav",{}
    yield short/"short.av","video",dict(**image,**audio,frames=5,fps=FPS)
    yield llvm/"score.bin","pc01",{}
    # perform_score_module emits six i32s and sixteen i8s per record.
    yield llvm/"score.states","stack",dict(stride=6*4+16)


class Subject(NamedTuple):
    name: str
    rect: tuple             # top, left, bottom, right


class Scene(NamedTuple):
    title: str
    a: Subject
    b: Subject

    def beam(self, key, start=0, count=FRAMES):
        # Half of the score accompanies each image aperture. Coordinates in
        # the audio relation are local to the actual, possibly ragged release.
        split = FRAMES//2
        lo,hi = (0,split) if key=="a" else (split,FRAMES)
        lo,hi = max(start,lo),min(start+count,hi)
        sound = (((lo-start)*STEP,(hi-start)*STEP),) if hi>lo else ()
        return Beam(rectangles=(getattr(self,key).rect,),sound=sound)


SCENES = (
    Scene("Aphelion",Subject("Ringed planet",(48,16,240,272)),Subject("Solar satellite",(48,288,240,480))),
    Scene("Night market",Subject("Soda machine",(48,48,272,208)),Subject("Ramen stall",(64,272,240,480))),
    Scene("Tide pool",Subject("Clownfish",(80,16,224,240)),Subject("Jellyfish",(48,288,272,464))),
    Scene("Daybreak local",Subject("Red tram",(112,16,240,224)),Subject("Windmill",(48,288,224,464))),
    Scene("Clockwork",Subject("Clock face",(48,16,272,240)),Subject("Brass gears",(64,272,272,480))),
    Scene("Glasshouse",Subject("Hummingbird",(48,16,272,272)),Subject("Dahlia",(48,288,224,448))),
    Scene("Side A",Subject("Turntable",(48,32,272,256)),Subject("Oscilloscope",(48,272,272,480))),
    Scene("Harbor light",Subject("Lighthouse",(48,48,240,192)),Subject("Sailing boat",(64,272,256,480))),
    Scene("Facet drive",Subject("Wire torus",(48,16,256,240)),Subject("Cut crystal",(48,272,256,480))),
    Scene("Altitude",Subject("Striped balloon",(32,32,256,208)),Subject("Biplane",(64,272,240,496))),
)
