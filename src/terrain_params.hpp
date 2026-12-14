#pragma once
// Terrain knobs, live in the UI (the Terrain panel).
namespace rg {

struct TerrainParams {
    float relief = 1.0f;       // scales hills and mountains (not the continental base)
    float valleyDepth = 1.0f;  // how deep winding valleys cut (0 = none, 1 = down to the valley floor)
    float oceanDepth = 4.0f;   // below sea level, depths are multiplied by this (coastlines don't move)

    // Countryside hills: two octaves of noise over the base terrain, each a
    // height (amplitude, m) and a scale (feature size, m)...
    float overlayHeight[2] = {185.0f, 33.0f};
    float overlayScale[2] = {2000.0f, 400.0f};
    bool overlayRidged = false;  // creased ridgelines instead of smooth hills
    // ... only in the wilds: large regions of hill country ...
    float wildCoverage = 0.65f;     // share of the land that is hill country (0..1)
    float wildScale = 45000.0f;     // size of hill-country regions (m)
    float wildFade = 0.15f;         // softness of their edges
    // ... cut by a network of winding flat channels, where freeways, towns
    // (and later rivers) settle.
    float channelScale = 14000.0f;  // spacing of the channel network (m)
    float channelWidth = 0.035f;    // channel width (relative)
    float channelFade = 0.05f;      // softness of the channel sides (relative)
    float shoreFade = 40.0f;        // hills fade in over this much height above the water

    // Erosion filter (after runevision's "fast and gorgeous erosion
    // filter"): branching gullies and ridges running down the slopes, worked
    // out per point. A light touch on steep faces only (the terrain's shape
    // is the noise's); none on moderate slopes or the flat.
    float erosionStrength = 0.15f;  // 0 = off
    float erosionScale = 250.0f;    // spacing of the largest gullies (m)
    int erosionOctaves = 3;         // each half the size of the last

    // Rivers: the winding zero lines of a noise field, carved into the land;
    // a slow "wetness" noise lets them start, end, widen and narrow (none in
    // the mountains). The surface is a smooth level: the continent plus a
    // share of the big hills (so not strictly downhill).
    bool rivers = true;
    float riverScale = 11000.0f;    // spacing of the river lines (m)
    float riverWidth = 90.0f;       // widest (m)
    // A second layer of big rivers, sparser and much wider (same surface
    // level, so they meet the small ones cleanly).
    float bigRiverScale = 35000.0f;
    float bigRiverWidth = 140.0f;

    bool operator==(const TerrainParams&) const = default;
};

}  // namespace rg
