/* ReUnix project code; not part of original Research Unix V7.
 * Minimal RENDER protocol constants and structures for Cairo/GTK. */
#ifndef _TRUEUNIX_X11_EXTENSIONS_RENDERPROTO_H
#define _TRUEUNIX_X11_EXTENSIONS_RENDERPROTO_H

#include <X11/Xlib.h>

typedef int XFixed;

#define PictTypeIndexed 0
#define PictTypeDirect 1

#define PictOpClear 0
#define PictOpSrc 1
#define PictOpDst 2
#define PictOpOver 3
#define PictOpOverReverse 4
#define PictOpIn 5
#define PictOpInReverse 6
#define PictOpOut 7
#define PictOpOutReverse 8
#define PictOpAtop 9
#define PictOpAtopReverse 10
#define PictOpXor 11
#define PictOpAdd 12
#define PictOpSaturate 13
#define PictOpDisjointClear 16
#define PictOpDisjointSrc 17
#define PictOpDisjointDst 18
#define PictOpDisjointOver 19
#define PictOpDisjointOverReverse 20
#define PictOpDisjointIn 21
#define PictOpDisjointInReverse 22
#define PictOpDisjointOut 23
#define PictOpDisjointOutReverse 24
#define PictOpDisjointAtop 25
#define PictOpDisjointAtopReverse 26
#define PictOpDisjointXor 27
#define PictOpConjointClear 32
#define PictOpConjointSrc 33
#define PictOpConjointDst 34
#define PictOpConjointOver 35
#define PictOpConjointOverReverse 36
#define PictOpConjointIn 37
#define PictOpConjointInReverse 38
#define PictOpConjointOut 39
#define PictOpConjointOutReverse 40
#define PictOpConjointAtop 41
#define PictOpConjointAtopReverse 42
#define PictOpConjointXor 43
#define PictOpMultiply 48
#define PictOpScreen 49
#define PictOpOverlay 50
#define PictOpDarken 51
#define PictOpLighten 52
#define PictOpColorDodge 53
#define PictOpColorBurn 54
#define PictOpHardLight 55
#define PictOpSoftLight 56
#define PictOpDifference 57
#define PictOpExclusion 58
#define PictOpHSLHue 59
#define PictOpHSLSaturation 60
#define PictOpHSLColor 61
#define PictOpHSLLuminosity 62
#define PictOpBlendMinimum 0x30
#define PictOpBlendMaximum 0x31
#define PictOpDisjointMinimum 0x10
#define PictOpDisjointMaximum 0x1f
#define PictOpConjointMinimum 0x20
#define PictOpConjointMaximum 0x2f

#define PictFormatType (1L << 0)
#define PictFormatDepth (1L << 1)
#define PictFormatRed (1L << 2)
#define PictFormatRedMask (1L << 3)
#define PictFormatGreen (1L << 4)
#define PictFormatGreenMask (1L << 5)
#define PictFormatBlue (1L << 6)
#define PictFormatBlueMask (1L << 7)
#define PictFormatAlpha (1L << 8)
#define PictFormatAlphaMask (1L << 9)
#define PictFormatColormap (1L << 10)

#define PictStandardARGB32 0
#define PictStandardRGB24 1
#define PictStandardA8 2
#define PictStandardA4 3
#define PictStandardA1 4
#define PictStandardNUM 5

#define CPRepeat (1 << 0)
#define CPAlphaMap (1 << 1)
#define CPAlphaXOrigin (1 << 2)
#define CPAlphaYOrigin (1 << 3)
#define CPClipXOrigin (1 << 4)
#define CPClipYOrigin (1 << 5)
#define CPClipMask (1 << 6)
#define CPGraphicsExposure (1 << 7)
#define CPSubwindowMode (1 << 8)
#define CPPolyEdge (1 << 9)
#define CPPolyMode (1 << 10)
#define CPDither (1 << 11)
#define CPComponentAlpha (1 << 12)
#define CPLastBit 12

#define RepeatNone 0
#define RepeatNormal 1
#define RepeatPad 2
#define RepeatReflect 3

#define FilterNearest "nearest"
#define FilterBilinear "bilinear"
#define FilterConvolution "convolution"
#define FilterGood "good"
#define FilterBest "best"
#define FilterFast "fast"
#define FilterAliasNone -1

#define SubPixelUnknown 0
#define SubPixelHorizontalRGB 1
#define SubPixelHorizontalBGR 2
#define SubPixelVerticalRGB 3
#define SubPixelVerticalBGR 4
#define SubPixelNone 5

typedef struct {
    XFixed matrix[3][3];
} XTransform;

typedef struct {
    unsigned short red;
    unsigned short green;
    unsigned short blue;
    unsigned short alpha;
} XRenderColor;

typedef struct {
    short red;
    short redMask;
    short green;
    short greenMask;
    short blue;
    short blueMask;
    short alpha;
    short alphaMask;
} XRenderDirectFormat;

typedef struct {
    XID id;
    int type;
    int depth;
    XRenderDirectFormat direct;
    Colormap colormap;
} XRenderPictFormat;

typedef struct {
    Bool repeat;
    Picture alpha_map;
    int alpha_x_origin;
    int alpha_y_origin;
    int clip_x_origin;
    int clip_y_origin;
    Pixmap clip_mask;
    Bool graphics_exposures;
    int subwindow_mode;
    Bool poly_edge;
    Bool poly_mode;
    Atom dither;
    Bool component_alpha;
} XRenderPictureAttributes;

typedef struct {
    int num_filters;
    char **filters;
} XRenderFilters;

typedef struct {
    unsigned short width;
    unsigned short height;
    short x;
    short y;
    short xOff;
    short yOff;
} XGlyphInfo;

typedef struct {
    short x;
    short y;
    short width;
    short height;
    short xOff;
    short yOff;
} XRenderGlyphInfo;

#endif

#define sz_xGlyphInfo 12
#define sz_xGlyphElt 16
#define sz_xRenderAddGlyphsReq 16

#define sz_xRenderCompositeGlyphs8Req 28
#define sz_xRenderCompositeGlyphs16Req 28
#define sz_xRenderCompositeGlyphs32Req 28
