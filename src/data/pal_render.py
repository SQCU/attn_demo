"""Render only information decoded by the shared reader, including unfinished cuts."""
from __future__ import annotations

import wave

import torch
from PIL import Image

from src.artifact_publication import atomic_binary_publication, write_bytes_atomic
from src.data.dataset_service import cpu_tensor_byte_view
from src.data.header import (
    synthesize_bytes, synthesize_memory, synthesize_sound, synthesize_text, synthesize_visual,
)


def _octets(t):
    return bytes(cpu_tensor_byte_view(t.contiguous()).view)


def rgb(target, frame):
    with atomic_binary_publication(target) as f:
        image(frame).save(f,format="PNG")


def sound(target, shape, pcm):
    with atomic_binary_publication(target) as f, wave.open(f,"wb") as w:
        w.setparams((shape.channels,2,shape.rate,0,"NONE",""))
        w.writeframes(_octets((pcm*32767).round().clamp_(-32768,32767).short()))


def render(directory, stem, shape, fields, components, reference=None):
    """Reference is only used by the signed difference sink."""
    directory.mkdir(parents=True,exist_ok=True)
    if "P" in components:
        write_bytes_atomic(directory/(stem+".prg.bin"),synthesize_bytes(fields,"P2",shape.program_bytes))
    if "T" in components:
        write_bytes_atomic(directory/(stem+".txt.bin"),synthesize_text(shape,fields))
    if "S" in components:
        write_bytes_atomic(directory/(stem+".state.bin"),_octets(synthesize_memory(shape,fields)))
    if "A" in components:
        pcm = synthesize_sound(shape,fields)
        sound(directory/(stem+".wav"),shape,pcm)
        if reference is not None:
            delta = synthesize_sound(shape,reference)-pcm
            sound(directory/(stem+"-difference.wav"),shape,4*delta)
    if "I" in components or "M" in components:
        frames = synthesize_visual(shape,fields)
        targets = synthesize_visual(shape,reference) if reference is not None else None
        for i,frame in enumerate(frames):
            rgb(directory/f"{stem}-{i}.png",frame)
            if targets is not None:
                rgb(directory/f"{stem}-difference-{i}.png",128+4*(next(targets)-frame))

def image(pixels):
    values = pixels[..., :3].round().clamp(0,255).byte()
    h,w = values.shape[:2]
    return Image.frombytes("RGB",(w,h),_octets(values))


def movie(ffmpeg, out, frames, fps, size, audio=None):
    """Bounded RGB pipe. Audio already has its declared sample clock."""
    import subprocess
    from src.artifact_publication import atomic_path_publication

    with atomic_path_publication(out) as dest:
        command = [str(ffmpeg),"-v","error","-y","-nostdin","-f","rawvideo","-pix_fmt","rgb24",
                   "-s",f"{size[0]}x{size[1]}","-r",str(fps),"-i","pipe:0"]
        if audio is not None:
            command += ["-i",str(audio),"-c:a","aac","-b:a","160k","-ar","48000"]
        command += ["-c:v","libx264","-crf","13","-preset","fast","-pix_fmt","yuv420p",
                    "-movflags","+faststart",str(dest)]
        with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
            with proc.stdin as pipe:
                for frame in frames:
                    pipe.write(frame.tobytes())
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode,command)
