# NeuralCarving project website

Static project page for **NeuralCarving: Controllable Normal Texture Generation for 3D Assets**.

This `gh-pages` branch contains the website. The `main` branch is reserved for the public code release.

## Preview

Serve this directory with a static HTTP server. Video seeking requires byte-range support. Opening `index.html` directly as a file does not support the ES modules and model loaders.

## Edit

- `index.html`: project information, author affiliations, resource links, and acknowledgements placeholder.
- `style.css`: layout and typography.
- `content.json`: precomputed examples, references, and camera settings.
- `app.js`, `materials.js`, `teaser-videos.js`: interactive viewers and video controls.

Keep resource paths relative so the site works under `/NeuralCarving/`. Refresh the CSS or JavaScript URL version in `index.html` after changing those files.

## Credits

Adapted from the project's interactive supplementary website. Three.js is bundled under its MIT license (`vendor/three/LICENSE`). Font licenses are included in `fonts/`. These third-party licenses do not license the research code or dataset, whose releases are forthcoming.
