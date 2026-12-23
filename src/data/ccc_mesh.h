#pragma once
#include "ccc_reader.h"

namespace ccc {
// Both endpoints attach to the bridge already paired on these machines.
// The exchange directory carries one ticket in each direction at open.
std::unique_ptr<Transport> mesh_input(const std::string& exchange);
void mesh_serve(const std::string& exchange,const FileSet& files,unsigned slots);
}
