#pragma once
// Connection audit: classifies every drawn road end by what it meets and
// measures how well the two sides match, so connection geometry can be
// checked numerically instead of by eye.
//
//   junction  the end is a leg of an at-grade junction (its pad takes over)
//   abut      it meets the ends of one or more roads head on (a road
//             continuing, a stem fanning into ramps, two freeways joining):
//             per travel direction the lanes on the far side must tile the
//             lanes on this side, paved extents and heights must agree
//   gore      it is a gore tip (a split or merge alongside another road):
//             the gap must open steadily from zero, heights must agree
//   loose     none of these: a road end left hanging
#include <cstdio>
#include <vector>

#include "gores.hpp"
#include "intersections.hpp"

namespace rg {

struct AuditStats {
    int ends = 0, junction = 0, unbuilt = 0, edge = 0, abut = 0, abutBad = 0, gore = 0, goreBad = 0, loose = 0, deadEnd = 0;
};

// Prints one line per problem (verbose: per connection) to out.
AuditStats auditConnections(const std::vector<const Road*>& roads, const std::vector<Intersection>& ixs,
                            const std::vector<Gore>& gores, std::FILE* out, bool verbose);

}  // namespace rg
