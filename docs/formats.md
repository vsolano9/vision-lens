# Image formats: what is decoded, corrected and refused

Inputs: PNG/APNG, JPEG/MPO, WebP, GIF, BMP, TIFF, TGA, DDS, ICO, PPM, QOI, AVIF and HEIC/HEIF (pillow-heif). PDF,
SVG, PSD, EXR/HDR and JPEG XL are refused with the conversion to make. EXIF orientation is applied once;
ICC profiles are reported, not applied. Transparency is applied at source precision: 16-bit gray tRNS keys before
reduction, 2/4-bit gray keys rescaled (Pillow drops them), a 16-bit RGB colour key refused; every PNG chunk's CRC is checked before decoding (Pillow skips IDAT CRCs), and a truncated chunk, a missing IEND or
an unknown critical chunk is refused; APNG pages, one-frame
animations included, are composed by Vision Lens to the PNG specification (undefined dispose/blend values
refused) (transparent start, separate default image as page 0, dispose and
SOURCE/OVER blend for every colour type; Pillow's own composition interpolates alpha and palette indices);
TGA is decoded by Vision Lens on Pillow's C unpackers (Pillow's TGA plugin inverts 1-bit alpha, cannot load
32-bit palettes and refuses 15-bit data): truecolour 15/16/24/32-bit, colour maps with 15/16/24/32-bit entries and
8/16-bit indices (an index outside the map is refused as damage), gray 1/8/16-bit, RLE, all four pixel origins;
files without a TGA suffix are recognised by the 2.0 footer. File areas are validated: every area the footer declares (developer directory and
each field it lists, the extension block, its colour-correction table, postage stamp and scan-line table) must lie
between the pixel data and the footer, pixels and palette must end before all of them, the extension's fields may
not overlap another area, run-length packets are walked and one that runs past the image is refused (Pillow crops
it silently); a contradiction is refused as damage, never trusted. Interleaved rows and run-length 1-bit data are refused. Its alpha follows the file: the 2.0 extension's attributes type (0 none, 1/2 undefined data, 3 alpha, 4
premultiplied), else the descriptor's alpha bits, with GIMP's 32-bit-palette alpha kept. Premultiplied DDS/TGA
alpha is converted to straight; DDS "opaque"/"custom" fourth channels and TGA extra channels the file does not
declare as alpha are shown opaque, each reported in `alpha_note`; PNG payloads of ICO files decode as PNGs. Pillow's BMP RLE4/RLE8 and QOI decoders are replaced by corrected
subclasses (DDS: uncompressed rows follow the declared pitch, masked RGB decodes in C passes, DX10 B8G8R8A8/X8 are
supported and other unsupported variants are refused with the conversion to make; DIB/ICO payloads: a 16/24/32-bit image's optional colour table is skipped, never read as pixels; GIF pages
are composed by Vision Lens to GIF89a (background-colour canvas, disposal to the global background colour, control
blocks scoped to one image; noted in `alpha_note` where browsers would show transparency instead); 16/32-bit BMP/DIB
bit-field layouts are decoded by their masks, including alpha masks and layouts Pillow refuses (ARGB1555,
ARGB4444, BI_ALPHABITFIELDS, 10-bit channels); mask channels wider than 8 bits report their precision and need `high_bit="reduce"` (exact integer scaling;
channels over 16 bits refused); PNM header comments end their token, numbers of any length are read, plain images are validated (only decimal samples up to maxval) and converted to binary for fast decoding, and multi-image raw PNM streams open as pages (size and page limits checked before any raster work); BMPs wrapping a
PNG/JPEG (BI_PNG/BI_JPEG) are refused with a remedy; GIF frames that wait for user input give no invented times
(also in handoffs); ICO
pixels must lie inside the entry's declared size; GIF Plain
Text extensions are refused with a remedy (Pillow drops them and leaks their transparency); ICO BMP payloads: the
AND mask is read where
the format places it after a validated layout (an icon written without one, as Pillow does, is shown opaque
and reported in `alpha_note`), a 32-bit icon whose alpha bytes are all zero uses its AND mask as
Windows does, and icons with screen-inverting (XOR) pixels or RLE-compressed colour data are refused with a PNG remedy; DDS luminance formats
such as A4L4 follow their masks; a TIFF layout Pillow cannot decode (classic or BigTIFF) is named ("unsupported or damaged TIFF variant (...)") with a convert-to-PNG remedy, WhiteIsZero high-bit TIFFs decode in both byte orders, and separate-plane (PlanarConfiguration 2) RGB/RGBA TIFFs at 8 or 16 bits decode exactly in both byte orders, compressed or not (Pillow read uncompressed 16-bit planes with 8-bit unpackers), while an uncompressed separate-plane layout Pillow has no exact unpacker for (such as CMYK16 or premultiplied alpha) is refused before decoding with a convert-to-PNG remedy; a YCbCr TIFF that is not JPEG-compressed (only Pillow's JPEG path converts YCbCr) is refused rather than shown as RGB (JPEG-compressed YCbCr matches an independent JPEG decode exactly); separate-plane TIFFs declaring FillOrder 2, separated TIFFs with non-CMYK inks (InkSet 2) or a DotRange other than the full sample range, and tiled TIFFs whose tile exceeds the 20 MP image limit (each tile is decoded whole) are refused before decoding with a PNG remedy; before Pillow opens a TIFF, its directory chain is walked (bounded, cycle-safe) and a page with more than 131,072 strips or tiles, more than 1,048,576 over all pages, or a directory with more than 4,096 entries is refused (Pillow builds a record per segment while opening), as is tag data beyond what the file holds (more than the file size in one directory, or twice it over all pages: Pillow reads each tag's data in full, even when many tags point at the same bytes), a directory table cut short by the end of the file, and big-endian BigTIFF (the decoder reads that header as classic TIFF); the same entry and tag-data bound guards every directory Pillow reads, including EXIF blocks in JPEG, PNG and WebP: a refused EXIF block is never expanded, the image still opens, and `orientation_applied` says the EXIF could not be read; a DDS holding more than one 2D surface (array, cubemap, volume or 3D texture) is refused before decoding with an export-to-PNG remedy, since only its first surface could be shown; BMP, DIB and ICO payloads: a black/white or gray colour
table no longer changes the index depth; BMP RLE: an
explicit row/column canvas, so empty scanlines, odd RLE4 absolute runs and run padding are right and
every run and delta is bounds-checked before writing; QOI: the colour index after a run, decoding bounded to the pixel payload with the end marker validated). Sources max 100 MB / 20 MP, 10,000 pages; the limit is checked before
anything is decoded (GIF canvases and ICO payloads are measured from the file before Pillow opens it; a test proves
every other accepted format opens lazily). Up to 256 tiles of 128-960 px
(default 640, overlapping). A server holds the 256 sessions used last; images are
evicted beyond 32 MP resident and reload on demand after a SHA-256 check (a changed file is refused, notes stay
reportable). A session's ledger (views, notes, findings) stays on disk until the session is closed, until nobody has
changed it for 7 days, or until it drops out of the 256 of the server that opened it with nothing noted in it and no
change by another server. 1024 views per session, 16 notes per view, 32 findings per note. Total process memory is
higher than resident source pixels.

Video (`.mp4 .mov .m4v .webm .mkv .avi .ts .mpg .wmv .flv`, `video.py`, PyAV): the frame shown at the asked second, counted from the first
frame; rotation metadata applied, HD without a colour tag read as BT.709, HDR not tone-mapped. The receipt names the
exact frame time.
