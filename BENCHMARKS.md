# How we tested Bedrock Vista and Horizon

[Back to Bedrock Vista](README.md) · Apple M4 Pro Mac mini · 24 GB unified memory

## Vista 181 terrain shimmer

*December 23, 2026 · Bedrock 26.60 · M4 Pro · 1683 × 944 · 6 native chunks · pre-surveyed world · hardware rays on · 4× MSAA*

When the camera moves, thin leaves and distant blocks can flicker. Vista 181 uses the camera and depth to find the same surface in the previous frame. It discards old color where the view reveals a new surface. Fine textures can look softer in motion.

We recorded each view immediately before and after the new filter on the same draw. We aligned consecutive images for camera motion and removed the local average brightness. The numbers below show the mean share of pixels where the remaining brightness changed by at least 10 levels out of 255 in a selected area.

| Area | Frame pairs | Before filtering | With filtering |
| --- | ---: | ---: | ---: |
| Jungle bamboo | 252 | 6.38% | 2.20% |
| Cliff above the waterfall | 216 | 13.24% | 2.01% |

These results cover two areas in a separate capture build. The public alpha starts with an empty terrain map. The capture used a world mapped in advance and a fixed sample count. The [Surface test](tests/TestSurface.m) moves a generated fence by half a pixel per frame and checks camera resets, depth changes, edits, sky and water.

## Vista 180 jungle flight

*December 23, 2026 · Bedrock 26.60 · 1683 × 944 · 6 native chunks · 512-chunk survey setting · Golden Hour · hardware rays off*

On a flight toward a jungle hillside in Vista 178, three groups of bamboo turned bright yellow as Bedrock changed how it drew the plants. Vista 180 uses the same lighting for a stem across those changes. All three groups stayed green when we repeated the flight. The display held 60 Hz across 718 measured frames on the repeat. The recorder saved 542 frames, so we checked display timing separately from video timing.

We compared 186 frames from each approach at 848 × 476. After compensating for camera motion, we counted pixels where the brightness difference exceeded 20/255 throughout a 3 × 3 neighborhood. The largest count fell from 3,003 to 218. The median stayed at one and the 95th percentile rose from 44 to 54. The biggest flashes disappeared on this route. Small changes in flowers and leaf transparency remain visible in some views.

The [Motion test](tests/TestMotion.mm) compares stems and leaves across two draw types and 64 sun angles. It also checks that a distant bright slope cannot bleed into a foreground silhouette. The [Brush test](tests/TestBrush.mm) checks fogged edges and the light reaching a shallow bed. Some bright tree edges remain in recorded views.

## Vista 179 waterfalls and block edges

*December 22, 2026 · Bedrock 26.60 · 1683 × 944 · 6 native chunks · 1× sampling · 512-chunk survey setting · Golden Hour · hardware rays off*

As we flew toward a waterfall, the game started drawing the nearby water while it was still the color of the fog. The waterfall briefly vanished. Vista 179 shades falling water consistently across the two views and blends in nearby detail between 61 and 34 blocks. Flat water keeps its own reflection and refraction.

We flew toward the same cliff at the same angle on both builds. On the way back we held the camera facing the waterfall. The return recordings differed slightly in pitch and timing.

| Measurement | Vista 178 | Vista 179 |
| --- | ---: | ---: |
| Sky-colored waterfall in stills during approach | 4 of 26 | 0 of 34 |
| Sky-colored waterfall in recorded frames on return | 76 of 356 | 0 of 359 |
| Displayed FPS during approach | 59.5 | 59.9 |
| Frame-to-frame color change at solid edges 92–129 blocks away, 90th percentile | 13/255 | 9/255 |

We sampled a 16 × 32 pixel strip centered horizontally, starting 26 pixels above the screen center. We counted a flash when median red exceeded median blue by more than 30 on a 0–255 scale. The check covers the middle of this waterfall under this sky. Daylight and live hardware rays still need separate checks.

For the edge measurement, we tracked the same visible block surfaces across frames. The single-sample filter softens horizontal and vertical depth steps while preserving texture changes on a flat face. Some shimmer remains. The [Motion test](tests/TestMotion.mm) checks both orientations, foreground objects and the waterfall blend using generated input.

## Vista 174–178 flight and vegetation

On fast descents, terrain can return briefly and disappear again before the game supplies a complete view. Vista 178 kept the calibrated cloud motion across those frames. The [Flight test](tests/TestFlight.m) exercises 1,380 camera positions, including repeated gaps and contradictory measurements. The [Travel test](tests/TestTravel.m) checks long steps, reordered terrain and when a stationary view can be reused.

We flew three unboosted Elytra descents on Vista 178 with the same resolution, sampling and chunk settings as above. The two hardware ray runs covered 542 and 693 blocks from takeoff to landing, averaging 47.3 and 49.9 displayed FPS from the first chunk crossing. With rays off the flight covered 675 blocks and averaged 52.9 FPS. We found no gaps longer than 50 ms with three or more displayed frames missing terrain. Shorter flickers could still escape this check.

Grass remained visible on the hillside approach as nearby terrain replaced the survey. We still see differences in jungle ground and rock color and some close foliage shimmer. These short flights do not establish performance over long journeys or at eight native chunks.

## Vista 171 shadows and native output

*December 21, 2026 · Bedrock 26.60 · 1683 × 944 · 6 native chunks · 1× sampling · 512-chunk survey setting*

Turning toward the water used to remove a tree from the shadow map and brighten the stone shore. Vista now uses surveyed terrain to fill in missing shadow casters. In the [Shadow test](tests/TestShadow.m), the submitted and surveyed versions of a block produced identical depth maps, including 182 shadow texels. We also verified the shadow on the same stone shelf from two directions in the game.

This fallback needs a camera match and a loaded terrain page. It approximates foliage with solid intervals. Fine leaf gaps and edits that the survey has yet to see can still differ.

With hardware rays enabled and the 1440p upscaling pass disabled, the Mac reported the following **displayed** rates from presentation timestamps at a 60 Hz target.

| Flight segment | Time | Average FPS | Longest frame |
| --- | ---: | ---: | ---: |
| Out along the coast | 21.6 s | 60.0 | 16.7 ms |
| Return along the coast | 20.0 s | 59.8 | 50.0 ms |
| Across new terrain | 26.3 s | 55.2 | 66.7 ms |
| Return across that terrain | 26.1 s | 57.1 | 66.7 ms |

The entire 245-second interval, including turns and stops, averaged 58.4 FPS. The horizon stayed active for all 14,337 world passes. Moving into new terrain still caused stalls. The different display path, sample count and native distance mean this flight cannot isolate the performance impact of the shadow change.

## Vista 170 over water

*December 21, 2026 · Bedrock 26.60 · 8 native chunks · 512-chunk survey setting*

A flat ocean surface gave Vista too little information to find the camera after loading a saved game. Vista now checks the shape of the seabed and rejects ambiguous matches. The distant coast came back when we reopened the ocean view. On a descent from height 108 to 66.5, the horizon stayed active for all 1,588 recorded frames, including six seconds above the water.

A second problem caused a dark ring around the player. At 55 blocks, the two render paths had used different estimates of water depth. We compared brightness immediately inside and outside that boundary, pairing deep water at the same depth in the same frame. Lower values mean a less visible seam.

| Average absolute brightness difference on a 0–255 scale | Vista 169 | Vista 170 |
| --- | ---: | ---: |
| Daylight | 10.87 | 1.70 |
| Sunset | 7.57 | 0.91 |

The ring disappeared in both test views. The wider daylight sweep still varied by 24.57 levels at the center, above our target of 16. Distant stone can look too dark and some foliage and solid blocks still shimmer in motion. Longer flights have also hit memory pressure. These short tests measure continuity on a surveyed route. They do not establish sustained frame rate or stability elsewhere.

## December 15, 2026 measurements

We tested three questions. Can Vista remember a distant building using only the multiplayer client? Can it maintain a full 512-chunk radius as the player moves through a surveyed world? How quickly can the standalone viewer render that terrain?

## 1. Can you still see the observatory?

**Yes. The central spire was 8,127.75 blocks from the camera at the end of the test.**

We placed an illuminated observatory on an unmodified Bedrock Dedicated Server 1.26.60.6 running locally. One spectator visited the building, then followed a scripted 8,032-block route across 503 consecutive chunk positions. The client and server both used a 10-chunk view distance.

Vista started with an empty map. It received no building plans, location hints or terrain from a second observer. It learned the shape and lighting of the observatory through the game’s own terrain draws.

We checked the final view against the faces Vista had recorded up close. **All 84 visible samples in the upper part of the observatory matched those faces.** The test demonstrates how a visited landmark can stay visible across a long journey. Unexplored areas can remain empty.

## 2. Does a 512-chunk radius hold up in motion?

**Yes. Vista covered all 832,698 distinct chunk columns required by the live flight.**

For this separate test, we assembled a landscape from repeated observations of a Bedrock world. A 512-chunk circle around one camera position contains 823,473 chunk columns. As the camera crosses a chunk boundary, a new strip comes into view. We checked the combined footprint of all ten camera positions in the live flight.

The Bedrock 26.60 client rendered at 1280 × 720 with 2× MSAA. Vista used MetalFX spatial upscaling and a full-resolution material pass for 2560 × 1440 output. Hardware rays and terrain detail were active throughout both six-second measurement windows.

| Live Vista flight | GPU frames completed per second | Copies submitted to the display layer per second |
| --- | ---: | ---: |
| First interval | 192.71 | 50.64 |
| Second interval | 207.81 | 56.26 |

The renderer can finish more frames than the display layer accepts. When a newer frame is ready, the queue can skip an older one. The display returned no usable presentation timestamps in this run, so **displayed gameplay FPS remains unmeasured**.

## 3. How fast is Horizon at 1440p?

The standalone viewer used a survey of **1,027,110 distinct chunk columns**, including a complete 560-chunk circle around the starting area. That extra margin let us move the camera across 29 chunk positions while keeping the entire 512-chunk radius covered. All three flight runs had **851,190 of 851,190** required columns.

Each result below is the average offscreen render rate over 3,600 frames with hardware ray tracing and 2560 × 1440 output. The viewer ran independently of Minecraft and the display refresh rate.

| Horizon rendering mode | Lake | High view | Moving flight |
| --- | ---: | ---: | ---: |
| Native 1440p, automatic detail | 194.27 FPS | 153.85 FPS | 167.55 FPS |
| Native 1440p, continuous block detail | 200.27 FPS | 153.79 FPS | 138.48 FPS |
| 720p with MetalFX temporal upscaling, continuous block detail | 268.48 FPS | 210.58 FPS | 216.17 FPS |

Automatic detail chooses when to use the individual block-top map. Continuous detail reads that map throughout the flight. In the continuous native flight, 99% of GPU completion intervals were at or below **7.96 ms**. The longest was **11.39 ms**. Of 3,599 intervals, 24 exceeded the 8.33 ms budget for 120 FPS.

### What does the extra detail buy?

At high zoom, a simplified coastline can put water where a narrow bank should be. We repeated four camera poses with the same weather and compared the visible surfaces against the survey. The older terrain model produced 55,163 land and water disagreements. With individual block tops enabled, the count fell to **zero** across those four views. The check covered 196,367 eligible land samples and 1,623,468 water samples in the new views.

The Silver Inlet images in the [README](README.md) come from a separate, small demo scene. The performance tests used the larger surveyed world.
