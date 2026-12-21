/* Offscreen OpenGL on the local Apple GPU. The fragment source also runs
 * in a WebGL2 consumer. The score contains no hardware-specific addresses. */
#define GL_SILENCE_DEPRECATION
#include <OpenGL/OpenGL.h>
#include <OpenGL/gl3.h>
#include <array>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
constexpr const char *vertex=R"gl(
void main(){
    vec2 uv=vec2(float((gl_VertexID<<1)&2),float(gl_VertexID&2));
    gl_Position=vec4(uv*2.0-1.0,0.0,1.0);
})gl";
GLuint compile(GLenum type,const char *src){
    GLuint shader=glCreateShader(type);
    const char *parts[]={"#version 410 core\n",src};
    glShaderSource(shader,2,parts,nullptr);
    glCompileShader(shader);
    GLint ok;
    glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if(!ok){
        char error[8192]={};
        glGetShaderInfoLog(shader,sizeof(error),nullptr,error);
        throw std::runtime_error(error);
    }
    return shader;
}

class Stage {
public:
    CGLContextObj ctx=nullptr;
    int width, height;
    GLuint screen=0, buffer=0, program=0, vertices=0, texture=0;
    GLint state=0;
    ~Stage(){
        if(ctx){
            CGLSetCurrentContext(ctx);
            glDeleteTextures(1,&texture);
            glDeleteFramebuffers(1,&screen);
            glDeleteRenderbuffers(1,&buffer);
            glDeleteVertexArrays(1,&vertices);
            glDeleteProgram(program);
            CGLSetCurrentContext(nullptr);
            CGLDestroyContext(ctx);
        }
    }
    void init(int w,int h,const char *source){
        width=w;height=h;
        CGLPixelFormatAttribute attributes[]={
            kCGLPFAAccelerated,kCGLPFAAllowOfflineRenderers,
            kCGLPFAOpenGLProfile,(CGLPixelFormatAttribute)kCGLOGLPVersion_GL4_Core,
            (CGLPixelFormatAttribute)0};
        CGLPixelFormatObj fmt=nullptr;
        GLint n;
        if(CGLChoosePixelFormat(attributes,&fmt,&n)!=kCGLNoError || !fmt)
            throw std::runtime_error("CGL could not select an accelerated 4.1 context");
        CGLError status=CGLCreateContext(fmt,nullptr,&ctx);
        CGLDestroyPixelFormat(fmt);
        if(status!=kCGLNoError || !ctx || CGLSetCurrentContext(ctx)!=kCGLNoError)
            throw std::runtime_error("CGL context creation failed");
        GLuint vs=compile(GL_VERTEX_SHADER,vertex),fs=compile(GL_FRAGMENT_SHADER,source);
        program=glCreateProgram();
        glAttachShader(program,vs); glAttachShader(program,fs);
        glLinkProgram(program);
        glDeleteShader(vs);glDeleteShader(fs);
        GLint ok;
        glGetProgramiv(program,GL_LINK_STATUS,&ok);
        if(!ok){
            char error[8192]={};
            glGetProgramInfoLog(program,sizeof(error),nullptr,error);
            throw std::runtime_error(error);
        }
        glUseProgram(program);
        glUniform2f(glGetUniformLocation(program,"resolution"),width,height);
        glUniform1i(glGetUniformLocation(program,"instrument"),0);
        state=glGetUniformLocation(program,"scene[0]");
        glGenVertexArrays(1,&vertices);
        glBindVertexArray(vertices);
        glGenFramebuffers(1,&screen);
        glBindFramebuffer(GL_FRAMEBUFFER,screen);
        glGenRenderbuffers(1,&buffer);
        glBindRenderbuffer(GL_RENDERBUFFER,buffer);
        glRenderbufferStorage(GL_RENDERBUFFER,GL_RGBA8,width,height);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_RENDERBUFFER,buffer);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER)!=GL_FRAMEBUFFER_COMPLETE)
            throw std::runtime_error("incomplete offscreen buffer");
        glGenTextures(1,&texture);
        glBindTexture(GL_TEXTURE_2D,texture);
        glTexImage2D(GL_TEXTURE_2D,0,GL_R32F,32,32,0,GL_RED,GL_FLOAT,nullptr);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
        glViewport(0,0,w,h);
        glPixelStorei(GL_PACK_ALIGNMENT,1);
        glDisable(GL_DITHER);
    }
    void draw(const float *frame,const int16_t *band){
        std::array<float,1024> pixels;
        for(int i=0;i<1024;i++)pixels[i]=band[i]/512.f;
        glUniform4fv(state,8,frame);
        glTexSubImage2D(GL_TEXTURE_2D,0,0,0,32,32,GL_RED,GL_FLOAT,pixels.data());
        glDrawArrays(GL_TRIANGLES,0,3);
    }
};
}
extern "C" {
void *prism_artist(int w,int h,const char *source,char *error,size_t capacity){
    try{
        auto artist=std::make_unique<Stage>();
        artist->init(w,h,source);
        return artist.release();
    }catch(const std::exception &e){
        std::snprintf(error,capacity,"%s",e.what());
        return nullptr;
    }
}
void prism_close(void *renderer){delete static_cast<Stage *>(renderer);}
const char *prism_device(void *renderer){
    CGLSetCurrentContext(static_cast<Stage *>(renderer)->ctx);
    return reinterpret_cast<const char *>(glGetString(GL_RENDERER));
}
int prism_frame(void *renderer,const float *frame,const int16_t *band,uint8_t *rgb){
    auto &a=*static_cast<Stage *>(renderer);
    CGLSetCurrentContext(a.ctx);
    a.draw(frame,band);
    glReadPixels(0,0,a.width,a.height,GL_RGBA,GL_UNSIGNED_BYTE,rgb);
    return glGetError();
}
}
