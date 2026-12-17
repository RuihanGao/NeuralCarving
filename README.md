# NeuralCarving project website

Static project page for **NeuralCarving: Controllable Normal Texture Generation for 3D Assets**.

The `gh-pages` branch contains the website. The `main` branch contains the implementation.

## Preview

Serve this directory with a static HTTP server. Video seeking requires byte-range support. Opening `index.html` directly as a file does not support the ES modules and model loaders.

## Viewer controls

Drag to rotate, or use the arrow keys when a viewer has focus. Use pinch, Ctrl + scroll, or the plus and minus keys to zoom. A normal scroll moves the page. On smaller screens, switch between linked examples using the tabs above each viewer. Auto-rotation respects the reduced motion preference.

Choose a gallery thumbnail or use the previous and next arrows to loop through 15 objects. Three are visible on desktop, one on phones. References shows the paired color and world-space normal inputs. The cabbage, well and boot use the original source-rendered references. The other twelve use the color and generated normal references from Figure 7.

Select Lens for a 3× close-up. Move the pointer to inspect, click to pin or release, and drag to rotate. On touch screens, tap to reposition the lens. With a viewport focused, Shift and the arrow keys move the lens. The lens renders a second camera view with the active materials and lighting.

## Edit

- `index.html`: project information, authors, resource links and the gallery.
- `style.css`: layout and typography.
- `content.json`: precomputed examples, references, and camera settings.
- `app.js` and `materials.js` provide interactive viewers and controls.
- `gallery/` contains meshes with losslessly packed 2048 × 2048 textures, reference images and rendered thumbnails. These GLBs use EXT_texture_webp.

Keep resource paths relative so the site works under `/NeuralCarving/`. Refresh the CSS or JavaScript URL version in `index.html` after changing those files.

## Credits

Adapted from the project's interactive supplementary website. Three.js is bundled under its MIT license (`vendor/three/LICENSE`). Font licenses are included in `fonts/`. See the implementation and model repositories for their respective licenses.

The movable magnifier takes interaction inspiration from [React Bits Focus Lens](https://reactbits.dev/micro/focus-lens). The implementation uses the existing Three.js renderer.
