# Bedrock Vista

**Hardware ray tracing and long-distance terrain for Minecraft Bedrock on Apple Silicon Macs.**

[Build and contribute](CONTRIBUTING.md) · [Vista 179 results](BENCHMARKS.md#vista-179-waterfalls-and-block-edges) · [Contact](#contact) · [Join the discussion](https://github.com/1JRobertson/bedrock-vista/discussions) · [M4 Pro benchmarks](BENCHMARKS.md)

On a multiplayer server set to **10 chunks**, we flew 8,032 blocks away from an illuminated observatory. When we looked back, we could still see its lights. Vista had started with an empty map and learned the landscape entirely from what Minecraft drew along the way.

![Sunlight reflecting off Silver Inlet between wooded slopes and a snow-capped ridge](images/silver-inlet-evening.png)

*Silver Inlet at sunset, rendered in Horizon, Vista’s standalone Metal viewer. All images on this page show our original demo landscape.*

[View the daylight scene](images/silver-inlet.png) · [Follow releases](https://github.com/1JRobertson/bedrock-vista/releases)

## How far can you see?

**Vista remembers where you’ve been.** As you explore, it records visible block faces and their lighting. When Minecraft unloads those chunks, Vista can still draw the skyline. Our observatory test ran on an unmodified local Bedrock server with one player, no server plugin and no preloaded map. Distant terrain stays as you last saw it until the client sees it again.

**With a surveyed world, Vista covered a 512-chunk radius in a moving game camera.** That’s 8,192 blocks in every direction. We checked every chunk position the flight required, including the new ground that came into range as the camera moved. The extra distance is visual. Minecraft still controls simulation, mobs and multiplayer.

## What Metal brings to Bedrock

Vista runs alongside Minecraft for Windows through [Bedrock for Mac](https://github.com/1JRobertson/bedrock-mac). Its Metal shaders use the terrain triangles, camera and lighting that the game sends to the GPU.

- **Light and shadow.** Hardware rays follow indirect light from nearby blocks and test whether sunlight reaches the surfaces they hit.
- **Water.** Moving waves bend the view of the riverbed and concentrate sunlight into shifting patterns on the bottom.
- **Sky.** A solar eclipse moves a shadow across the landscape. At night, the same aurora lights the sky and appears in the water.

| Through the shallows | Under the aurora |
| --- | --- |
| [![Submerged terraces visible through ripples in Silver Inlet](images/silver-inlet-shallows.png)](images/silver-inlet-shallows.png) | [![Green northern lights reflected between the trees](images/silver-inlet-night.png)](images/silver-inlet-night.png) |

## Fly through the landscape with Horizon

Horizon is a standalone macOS viewer built on the same rendering technology. Pick a distant point to fly there, take control during a recorded tour, or switch to a telescope view. Horizon can explore a saved landscape without opening Minecraft.

On an **M4 Pro**, Horizon averaged **167.55 FPS offscreen at native 1440p** during a flight with full 512-chunk coverage. With individual block tops enabled throughout, it averaged **138.48 FPS**. [See the test setup, frame times and separate live-game measurements.](BENCHMARKS.md)

## Build the Vista 179 renderer

Vista 179 keeps distant waterfalls visible as nearby terrain loads and softens shimmer along block edges. It also includes the Elytra tracking and grass fixes from the earlier flight tests. [See the flight results and remaining limitations.](BENCHMARKS.md#vista-179-waterfalls-and-block-edges)

The [renderer source](renderer/) is available for personal builds, modifications and contributions. On an Apple Silicon Mac with macOS 15 or newer, Python 3.9+ and the Apple command line tools, run the following from the repository root.

```sh
python3 tools/build.py --test
```

This builds the native renderer library and runs eleven tests using generated scenes and data. You can work on water, terrain, lighting or frame output without installing Minecraft. [Find a starting point and send a pull request.](CONTRIBUTING.md)

## Availability

**Playable builds of Vista and Horizon are in private preview.** This repository contains the Vista renderer library. The game host, launcher and Minecraft files are separate. Official builds will appear under [Releases](https://github.com/1JRobertson/bedrock-vista/releases).

To play today, [Bedrock for Mac](https://github.com/1JRobertson/bedrock-mac) runs a separately owned copy of Minecraft for Windows on macOS. Its public release runs independently of Vista. Vista is built for Bedrock Edition and does not load Java Edition shader packs.

## Contact

I’m **1JRobertson**, the developer of Vista and Horizon. I’d love to hear what you want to try on your Mac.

**Press, collaborations and private inquiries** — [jake@jrsoftware.ca](mailto:jake@jrsoftware.ca?subject=Bedrock%20Vista)

### Join the conversation on GitHub

- [Ask a question](https://github.com/1JRobertson/bedrock-vista/discussions/categories/q-a) about compatibility, performance or how the renderer works.
- [Share an idea](https://github.com/1JRobertson/bedrock-vista/discussions/categories/ideas) for Vista or Horizon.
- [Introduce yourself in General](https://github.com/1JRobertson/bedrock-vista/discussions/categories/general) if you’re interested in testing the preview. Include your Mac chip and what you’d like to try.
- [Report a graphics or startup problem](https://github.com/1JRobertson/bedrock-vista/issues/new?template=graphics.yml) if you’re already testing a build.

Discussions and issues are public. Keep email addresses, private proposals, account details, sign-in codes, game files, world saves and full logs out of posts.

## License

The [source license](LICENSE) lets you build and modify Vista for personal use, share free source forks and contribute patches. Resale and paid bundles are prohibited. [Official builds have separate terms](LICENSE-BUILDS).

Bedrock Vista is an independent project by 1JRobertson, unaffiliated with Mojang, Microsoft or Apple. Bedrock for Mac and third-party software retain their own licenses.
