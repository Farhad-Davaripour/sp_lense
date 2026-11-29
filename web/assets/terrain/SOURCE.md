# Terrain texture sources

These are optimized, color-graded derivatives of two photoscanned, seamless [Poly Haven](https://polyhaven.com/) textures. Poly Haven publishes its assets under [CC0](https://polyhaven.com/license), including redistribution in this site. Attribution is voluntary; it is retained here for provenance.

| Local maps | Original asset and author | Exact 1K PNG sources |
| --- | --- | --- |
| `rock-color.webp`, `rock-normal.webp` | [Dry Riverbed Rock](https://polyhaven.com/a/dry_riverbed_rock), Amal Kumar; coarse fractured and stratified stone | [Diffuse](https://dl.polyhaven.org/file/ph-assets/Textures/png/1k/dry_riverbed_rock/dry_riverbed_rock_diff_1k.png) · [Normal GL](https://dl.polyhaven.org/file/ph-assets/Textures/png/1k/dry_riverbed_rock/dry_riverbed_rock_nor_gl_1k.png) |
| `snow-color.webp`, `snow-normal.webp` | [Snow Field Aerial](https://polyhaven.com/a/snow_field_aerial), Rob Tuytel; patchy snow and granular exposed ground | [Diffuse](https://dl.polyhaven.org/file/ph-assets/Textures/png/1k/snow_field_aerial/snow_field_aerial_col_1k.png) · [Normal GL](https://dl.polyhaven.org/file/ph-assets/Textures/png/1k/snow_field_aerial/snow_field_aerial_nor_gl_1k.png) |

The four original 1K PNGs were checked against the MD5 values in Poly Haven's [rock files API](https://api.polyhaven.com/files/dry_riverbed_rock) and [snow files API](https://api.polyhaven.com/files/snow_field_aerial). Diffuse derivatives remain 1024 × 1024 WebP at quality 88. Their **sRGB** source pixels were converted to linear light before preserving photographed luminance while remapping the rock to cool slate grey and lifting dark snow aggregate to subtle dirty-white/blue; the result was converted back to sRGB for display.

The normal maps are 512 × 512 lossless WebP, downsampled from the 1K sources. They use linear RGB and the [OpenGL +Y convention](https://docs.polyhaven.com/technical-standards/textures).
