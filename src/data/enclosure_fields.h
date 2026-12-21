#pragma once
#include "enclosure_changes.h"
#include <memory>
#include <tuple>

namespace enclosure {
struct Relation {
  List entries;
};
using Rows = std::shared_ptr<Relation>;
using Sections = std::vector<Rows>;
using Shape = std::vector<std::tuple<U,U,U>>;  // extent and signed alternatives
using Boundary = std::tuple<U,U,U>;            // section, tokens, octets

struct Session : Cursor {
  using Cursor::Cursor;
  U answer = 0;
  Headers base, fields;
  std::vector<U> limits;
  Bytes text;
  Sections rows;
  Shape shape;
  std::vector<Boundary> published;

  Flow choice(Role role, U n, U proposed) {
    answer = co_await ask(role,n,proposed);
  }
  Flow body() {
    List occupied;
    if (writing) {
      if (rows.size() != shape.size()) throw invalid_argument("section count");
      for (U k = 0; k < rows.size(); ++k) {
        if (!rows[k]->entries.empty()) occupied.push_back({k,1});
      }
    } else {
      rows.clear();
      for (size_t k = 0; k < shape.size(); ++k)
        rows.push_back(std::make_shared<Relation>());
    }
    auto enter = [&](Entry e) -> Flow {
      const auto [n,p,m] = shape[e.site];
      co_await changes(*this,Value,n,{p,m},rows[e.site]->entries,true);
      cut();
      published.emplace_back(e.site,ids.size(),wire.size());
    };
    co_await changes(*this,Route,shape.size(),{1,0},occupied,false,enter);
  }
  Flow flat(U count, Alternatives a) {
    co_await changes(*this,Value,count,a,rows.front()->entries);
  }
};
}  // namespace enclosure
