# Third-party notices

## stb_image.h

- File: `third_party/stb_image.h`
- Source: https://github.com/nothings/stb
- License: public domain, or MIT (dual-licensed by the author)

Used for decoding JPEG/PNG thumbnails in `examples/location_app.cpp`.

## Vulkan / glslc / Mesa

Not vendored. The build uses the system Vulkan headers and `glslc` from the
Vulkan SDK or distribution packages. The CI/demo environment uses Mesa's
lavapipe software Vulkan driver for headless tests.
