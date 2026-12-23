# Bedrock Vista

**Hardware ray tracing and long-distance terrain for Minecraft Bedrock on Apple Silicon Macs.**

**[Download the Vista 181 public alpha (14.5 MB ZIP)](https://github.com/1JRobertson/bedrock-vista/releases/download/v181-preview.1/Vista-181-source.zip)** · [Setup](#play-on-your-mac) · [Release notes and checksum](https://github.com/1JRobertson/bedrock-vista/releases/tag/v181-preview.1)

The preview builds a launcher on your Mac. Vista requires **Bedrock 26.60 and DXMT 0.80**. The named ZIP includes both the launcher and the renderer. GitHub’s automatic source archives contain the renderer alone.

[Build and contribute](CONTRIBUTING.md) · [Vista 181 shimmer tests](BENCHMARKS.md#vista-181-terrain-shimmer) · [Contact](#contact) · [Join the discussion](https://github.com/1JRobertson/bedrock-vista/discussions) · [M4 Pro benchmarks](BENCHMARKS.md)

On a multiplayer server set to **10 chunks**, we flew 8,032 blocks away from an illuminated observatory. When we looked back, we could still see its lights. Vista had started with an empty map and learned the landscape entirely from what Minecraft drew along the way.

![Sunlight reflecting off Silver Inlet between wooded slopes and a snow-capped ridge](images/silver-inlet-evening.png)

*Silver Inlet at sunset, rendered in Horizon, Vista’s standalone Metal viewer. All images on this page show our original demo landscape.*

[View the daylight scene](images/silver-inlet.png) · [Follow releases](https://github.com/1JRobertson/bedrock-vista/releases)

## Play on your Mac

You’ll need Apple Silicon, macOS 15 or later, Apple Command Line Tools and a Microsoft account that owns **Minecraft for Windows**. Minecraft is a separate download. A fresh setup needs internet and at least 12 GiB of free space. It may install Rosetta, Homebrew and build tools.

1. Save and quit Minecraft and back up your worlds. Extract [Vista-181-source.zip](https://github.com/1JRobertson/bedrock-vista/releases/download/v181-preview.1/Vista-181-source.zip) to a permanent folder without spaces, such as `~/Vista-181`.
2. Open **Play.command**. Choose **1** for a new setup or **2** to reuse a trusted Bedrock for Mac source folder containing `Start.command`, `game` and `runtime`. Keep the folder after setup. New installations store game data and worlds inside it.
3. Open **Player/Bedrock for Mac.app**, select **Vista** and press **Play**. Try a disposable Creative world first. Save and fully quit before changing worlds, toggling hardware rays or switching back to **Standard**.

**Upgrading from Vista 179 or 180?** Extract 181 into a new folder. Keep the old folder and choose **2** to reuse the same installation. If you originally chose new setup in 180, select the old `Vista-180/bedrock-mac` folder. For 179, select `Vista-179/bedrock-mac`. These folders can contain your game and saves.

**Already have Bedrock for Mac?** You can check compatibility before building. From the extracted folder, replace the example path with your own.

```sh
./Play.command --check --host "$HOME/git/bedrock-mac"
```

The ZIP includes `AGENTS.md` for command-line setup. A fresh Microsoft download may be a different game version. If Vista rejects it, keep your installation and use Standard through the original `Start.command`. Please [report the version](https://github.com/1JRobertson/bedrock-vista/issues/new/choose).

The playtest starts with an empty terrain cache each session. Fly away from a landmark and look back. The 512-chunk survey below is a separate test. See [what we verified and what still needs testing](https://github.com/1JRobertson/bedrock-vista/releases/tag/v181-preview.1).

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

## Build the Vista 181 renderer

Vista 181 reduces shimmer on trees, bamboo and cliffs as you move. The renderer uses camera movement and depth to find the same surface in the previous frame. It skips old color when a new surface comes into view. [See the paired gameplay measurements and limitations.](BENCHMARKS.md#vista-181-terrain-shimmer)

The [renderer source](renderer/) is available for personal builds, modifications and contributions. On an Apple Silicon Mac with macOS 15 or newer, Python 3.9+ and the Apple command line tools, run the following from the repository root.

```sh
python3 tools/build.py --test
```

This builds the native renderer library and runs eleven tests using generated scenes and data. You can work on water, terrain, lighting or frame output without installing Minecraft. [Find a starting point and send a pull request.](CONTRIBUTING.md)

The [playtest ZIP](https://github.com/1JRobertson/bedrock-vista/releases/tag/v181-preview.1) includes a Vista-enabled version of [Bedrock for Mac](https://github.com/1JRobertson/bedrock-mac). The standalone Horizon viewer remains in private preview.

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
