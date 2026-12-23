// Cold acquisition only. Never called by the asynchronous reader.
#pragma once
#include <cerrno>
#include <filesystem>
#include <fcntl.h>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;
namespace ccc::files {
inline void command(std::vector<std::string> v,const std::filesystem::path& out="/dev/null") {
    std::vector<char*> args;
    for (auto& s:v) args.push_back(s.data());
    args.push_back(nullptr);
    posix_spawn_file_actions_t a;
    posix_spawn_file_actions_init(&a);
    posix_spawn_file_actions_addopen(&a,1,out.c_str(),O_WRONLY|O_CREAT|O_TRUNC,0644);
    pid_t child;
    auto rc=posix_spawnp(&child,args[0],&a,nullptr,args.data(),environ);
    posix_spawn_file_actions_destroy(&a);
    if (rc) throw std::system_error(rc,std::generic_category(),v[0]);
    int status=0;
    while (waitpid(child,&status,0)<0) {
        if (errno!=EINTR) throw std::system_error(errno,std::generic_category(),"waitpid");
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status)) throw std::runtime_error("producer failed "+v[0]);
}
} // namespace ccc::files
