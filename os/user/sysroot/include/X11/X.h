/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_X_H
#define _TRUEUNIX_X11_X_H

#include <stdint.h>
#define _Xconst const

typedef uint32_t XID;
typedef XID Window;
typedef XID Drawable;
typedef XID Font;
typedef XID Pixmap;
typedef XID Cursor;
typedef XID Colormap;
typedef XID Atom;
typedef XID VisualID;
typedef XID KeySym;
typedef XID GContext;
typedef XID Picture;
typedef XID GlyphSet;
typedef uint32_t Time;
#ifndef Bool
typedef int Bool;
#endif
#ifndef Status
typedef int Status;
#endif
typedef uint8_t KeyCode;

#ifndef True
#define True 1
#endif
#ifndef False
#define False 0
#endif
#ifndef None
#define None 0L
#endif
#ifndef Success
#define Success 0
#endif

#define ShiftMapIndex 0
#define LockMapIndex 1
#define ControlMapIndex 2
#define Mod1MapIndex 3
#define Mod2MapIndex 4
#define Mod3MapIndex 5
#define Mod4MapIndex 6
#define Mod5MapIndex 7

#define NoEventMask            0L
#define KeyPressMask           (1L << 0)
#define KeyReleaseMask         (1L << 1)
#define ButtonPressMask        (1L << 2)
#define ButtonReleaseMask      (1L << 3)
#define EnterWindowMask        (1L << 4)
#define LeaveWindowMask        (1L << 5)
#define PointerMotionMask      (1L << 6)
#define PointerMotionHintMask  (1L << 7)
#define Button1MotionMask      (1L << 8)
#define Button2MotionMask      (1L << 9)
#define Button3MotionMask      (1L << 10)
#define ButtonMotionMask       (1L << 11)
#define KeymapStateMask        (1L << 12)
#define ExposureMask           (1L << 15)
#define VisibilityChangeMask   (1L << 16)
#define StructureNotifyMask    (1L << 17)
#define ResizeRedirectMask     (1L << 18)
#define SubstructureNotifyMask (1L << 19)
#define SubstructureRedirectMask (1L << 20)
#define FocusChangeMask        (1L << 21)
#define PropertyChangeMask     (1L << 22)
#define ColormapChangeMask     (1L << 23)
#define OwnerGrabButtonMask    (1L << 24)

#define KeyPress         2
#define KeyRelease       3
#define ButtonPress      4
#define ButtonRelease    5
#define MotionNotify     6
#define EnterNotify      7
#define LeaveNotify      8
#define FocusIn          9
#define FocusOut         10
#define KeymapNotify     11
#define Expose           12
#define GraphicsExpose   13
#define NoExpose         14
#define VisibilityNotify 15
#define CreateNotify     16
#define DestroyNotify    17
#define UnmapNotify      18
#define MapNotify        19
#define MapRequest       20
#define ReparentNotify   21
#define ConfigureNotify  22
#define ConfigureRequest 23
#define GravityNotify    24
#define ResizeRequest    25
#define CirculateNotify  26
#define CirculateRequest 27
#define PropertyNotify   28
#define SelectionClear   29
#define SelectionRequest 30
#define SelectionNotify  31
#define ColormapNotify   32
#define ClientMessage    33
#define MappingNotify    34
#define LASTEvent        36

#define Button1 1
#define Button2 2
#define Button3 3
#define Button4 4
#define Button5 5

#define InputOutput 1
#define LSBFirst 0
#define MSBFirst 1
#define TrueColor 4
#define DirectColor 5
#define PseudoColor 3
#define StaticColor 2
#define GrayScale 1
#define StaticGray 0
#define InputOnly   2

#define CopyFromParent 0L

#define PropModeReplace 0
#define PropModePrepend 1
#define PropModeAppend  2

#define AnyPropertyType 0L

#define BadRequest 1
#define BadValue 2
#define BadWindow 3
#define BadPixmap 4
#define BadAtom 5
#define BadCursor 6
#define BadFont 7
#define BadMatch 8
#define BadDrawable 9
#define BadAccess 10
#define BadAlloc 11
#define BadColormap 12
#define BadGContext 13
#define BadIDChoice 14
#define BadName 15
#define BadLength 16
#define BadImplementation 17

#define AnyModifier (1L << 15)
#define AnyKey 0L
#define AnyButton 0L

#define AsyncPointer 0
#define SyncPointer 1
#define ReplayPointer 2
#define AsyncKeyboard 3
#define SyncKeyboard 4
#define ReplayKeyboard 5
#define AsyncBoth 6
#define SyncBoth 7

#define MappingModifier 0
#define MappingKeyboard 1
#define MappingPointer 2
#define PropertyNewValue 0
#define PropertyDelete 1

#define RetainPermanent 1
#define RetainTemporary 2

#define PointerRoot 1L

#define ShiftMask   (1L << 0)
#define LockMask    (1L << 1)
#define ControlMask (1L << 2)
#define Mod1Mask    (1L << 3)
#define Mod2Mask    (1L << 4)
#define Mod3Mask    (1L << 5)
#define Mod4Mask    (1L << 6)
#define Mod5Mask    (1L << 7)
#define Button1Mask (1L << 8)
#define Button2Mask (1L << 9)
#define Button3Mask (1L << 10)

#define CWBackPixmap       (1L << 0)
#define CWBackPixel        (1L << 1)
#define CWBorderPixmap     (1L << 2)
#define CWBorderPixel      (1L << 3)
#define CWBitGravity       (1L << 4)
#define CWWinGravity       (1L << 5)
#define CWBackingStore     (1L << 6)
#define CWBackingPlanes    (1L << 7)
#define CWBackingPixel     (1L << 8)
#define CWOverrideRedirect (1L << 9)
#define CWSaveUnder        (1L << 10)
#define CWEventMask        (1L << 11)
#define CWDontPropagate    (1L << 12)
#define CWColormap         (1L << 13)
#define CWCursor           (1L << 14)
#define CWX                (1L << 0)
#define CWY                (1L << 1)
#define CWWidth            (1L << 2)
#define CWHeight           (1L << 3)
#define CWBorderWidth      (1L << 4)
#define CWSibling          (1L << 5)
#define CWStackMode        (1L << 6)

#define GCFunction          (1L << 0)
#define GCPlaneMask         (1L << 1)
#define GCForeground        (1L << 2)
#define GCBackground        (1L << 3)
#define GCLineWidth         (1L << 4)
#define GCLineStyle         (1L << 5)
#define GCCapStyle          (1L << 6)
#define GCJoinStyle         (1L << 7)
#define GCFillStyle         (1L << 8)
#define GCFillRule          (1L << 9)
#define GCTile              (1L << 10)
#define GCStipple           (1L << 11)
#define GCTileStipXOrigin   (1L << 12)
#define GCTileStipYOrigin   (1L << 13)
#define GCFont              (1L << 14)
#define GCSubwindowMode     (1L << 15)
#define GCGraphicsExposures (1L << 16)
#define GCClipXOrigin       (1L << 17)
#define GCClipYOrigin       (1L << 18)
#define GCClipMask          (1L << 19)
#define GCDashOffset        (1L << 20)
#define GCDashList          (1L << 21)
#define GCArcMode           (1L << 22)

#define GXclear        0x0
#define GXand          0x1
#define GXandReverse   0x2
#define GXcopy         0x3
#define GXandInverted  0x4
#define GXnoop         0x5
#define GXxor          0x6
#define GXor           0x7
#define GXnor          0x8
#define GXequiv        0x9
#define GXinvert       0xa
#define GXorReverse    0xb
#define GXcopyInverted 0xc
#define GXorInverted   0xd
#define GXnand         0xe
#define GXset          0xf

#define XYBitmap 0
#define XYPixmap 1
#define ZPixmap  2

#define NotifyNormal 0
#define NotifyGrab 1
#define NotifyUngrab 2
#define NotifyWhileGrabbed 3

#define Unsorted 0
#define YSorted 1
#define YXSorted 2
#define YXBanded 3
#define NotifyNormal 0
#define NotifyAncestor 1
#define NotifyVirtual 2
#define NotifyInferior 3
#define NotifyNonlinear 4
#define NotifyNonlinearVirtual 5
#define Above 0
#define Below 1
#define TopIf 2
#define BottomIf 3
#define Opposite 4

typedef struct {
    short x;
    short y;
    unsigned short width;
    unsigned short height;
} XRectangle;

#endif

#define FillSolid 0
#define FillTiled 1
#define FillStippled 2
#define FillOpaqueStippled 3
#define LineSolid 0
#define LineOnOffDash 1
#define LineDoubleDash 2
#define CapNotLast 0
#define CapButt 1
#define CapRound 2
#define CapProjecting 3
#define JoinMiter 0
#define JoinRound 1
#define JoinBevel 2

#define GenericEvent 35

#define NotifyPointer 6
#define NotifyPointerRoot 7
#define NotifyDetailNone 8

#define KBKeyClickPercent (1L<<0)
#define KBBellPercent (1L<<1)
#define KBBellPitch (1L<<2)
#define KBBellDuration (1L<<3)
#define KBLed (1L<<4)
#define KBLedMode (1L<<5)
#define KBKey (1L<<6)
#define KBAutoRepeatMode (1L<<7)
