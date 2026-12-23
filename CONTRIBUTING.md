# Contributing to Bedrock Vista

You can contribute without a copy of Minecraft. Fork the repository, create a branch, and open a pull request against `main`. Keep each change focused on one behavior.

## Build locally

Use an Apple Silicon Mac with macOS 15 or newer, Apple's command line tools and native arm64 Python 3.9 or newer. Run these commands from the repository root.

```sh
python3 tools/build.py
python3 tools/build.py --test Seabed
python3 tools/build.py --test
```

The first command builds `build/libVista.a` for arm64. The second exercises position recovery over a synthetic seabed, including two identical locations where the renderer must reject the match. The last runs all eleven tests one at a time with Metal validation. The graphics tests need a compatible Metal GPU. We tested on an M4 Pro.

For a quick check on other systems, `python3 tools/build.py --headers` assembles the shader source into `build/Vista.h` and `build/Shader.h`. Only the Mac tests compile and execute Metal. Edit the original files under `renderer/`. Files in `build/` are generated.

## Pick a starting point

| If you're working on | Start here | Focused test |
| --- | --- | --- |
| Position above the sea | [Wide.h](renderer/vista/Wide.h) and [ProfileBook.h](renderer/vista/ProfileBook.h) | Seabed |
| Terrain during fast flight and Elytra descent | [Flight.h](renderer/vista/Flight.h) and [Client.inc](renderer/vista/Client.inc) | Flight, Travel |
| Waterfalls and distant block edges | [Composite.metal](renderer/vista/Composite.metal) and [Light.metal](renderer/light/Light.metal) | Motion |
| Grass and foliage | [Plants.metal](renderer/vista/Plants.metal) and [Materials.metal](renderer/vista/Materials.metal) | Brush, Surface |
| Shadows while turning | [Strata.metal](renderer/vista/Strata.metal) and [Renderer.inc](renderer/light/Renderer.inc) | Shadow |
| Draw calls and surfaces | [Batches.inc](renderer/vista/Batches.inc) and [Surface.inc](renderer/vista/Surface.inc) | Batches, Surface |
| Water and the distant shore | [Vista.metal](renderer/vista/Vista.metal) and [Refraction.metal](renderer/vista/Refraction.metal) | Refraction, Weather |
| Texture filtering and lighting | [Materials.metal](renderer/vista/Materials.metal) and [Light.metal](renderer/light/Light.metal) | Brush, Motion |
| Final image | [Output.m](renderer/vista/Output.m) | Output |

The library receives draw and camera inputs from a host through [Light.h](renderer/light/Light.h). The game host, launcher, recorded worlds and runtime are separate. Tests use generated inputs. A passing test cannot establish in-game frame rate or eliminate all visual artifacts.

## Send a change

Describe how to reproduce the problem, what changed and which checks you ran. A small generated example that fails before a fix is especially useful. For rendering changes, compare the same view and lighting. Tell us about anything you couldn't test.

Only submit work you have the right to share. Keep game binaries, extracted assets, saves, account details, full logs, machine-specific paths and compiled files out of patches. Report bugs through [Issues](https://github.com/1JRobertson/bedrock-vista/issues) or discuss a larger idea in [Discussions](https://github.com/1JRobertson/bedrock-vista/discussions).

You keep ownership of your contributions. By submitting them for inclusion, you agree to [the source license, including section 4](LICENSE), which lets the project include your work in source and official builds. Resale and paid bundles are prohibited.
