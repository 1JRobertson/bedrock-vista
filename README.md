# Bedrock Vista · Minecraft Bedrock graphics on Apple Silicon Macs

Bedrock Vista is an experimental renderer for **Minecraft Bedrock Edition on macOS**. It uses Apple Metal shaders for lighting, shadows and water, and extends the visible landscape beyond the game's render distance.

**Private preview.** Vista and Horizon have no public download yet. The renderer source is private. To play the Windows edition on a Mac today, see [Bedrock for Mac](https://github.com/1JRobertson/bedrock-mac). Its current public release runs independently of Vista.

![A river between two wooded ridges in the standalone Horizon viewer](images/silver-inlet.png)

*Silver Inlet, an original demonstration landscape rendered in Horizon. This image was generated without Minecraft or a player save.*

## What works in the prototype?

### Can I use shaders with Minecraft Bedrock on a Mac?

Vista has run inside Minecraft for Windows through the Bedrock for Mac adapter on an M4 Pro. It adds a Metal lighting pass while Minecraft handles gameplay, entities and the interface. The prototype uses hardware ray tracing for indirect light and sunlight visibility. It requires a compatible adapter and a separately owned copy of Minecraft for Windows. It does not load Java Edition shader packs.

### How does extended render distance work?

Vista remembers terrain the game has already drawn. When nearby chunks unload, distant hills and buildings can stay visible. This changes what you can see. It does not increase simulation distance or make a multiplayer server send unseen chunks.

In a local multiplayer test, the renderer retained a previously visited structure more than 8,000 blocks away. A separate flight test used a pre-surveyed landscape to cover a 512-chunk radius along the route. Those tests do not establish that every server or an unexplored world will look like the surveyed landscape.

### What is Horizon?

Horizon is a standalone Metal terrain viewer. You can fly through a saved landscape without launching Minecraft. The Silver Inlet scene above is a small, original demo. Performance measurements from the viewer describe the viewer alone.

## Downloads and usage

Official builds will appear under [Releases](https://github.com/1JRobertson/bedrock-vista/releases). Review the [end-user license](LICENSE) before installing. Share a link to the release page instead of mirroring a build. You may share screenshots and videos subject to the rights of other content owners.

The separate Bedrock for Mac project and third-party software keep their own licenses. Vista is an independent project by 1JRobertson, unaffiliated with Mojang, Microsoft or Apple.

## Reporting an issue

Use [Issues](https://github.com/1JRobertson/bedrock-vista/issues) for graphics or startup problems specific to Vista or Horizon. Include the version, Mac chip, macOS version and steps to reproduce. Never post account information, sign-in codes, game files, world saves or full logs.
