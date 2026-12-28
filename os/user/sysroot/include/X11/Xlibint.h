/* ReUnix project code; not part of original Research Unix V7.
 * Minimal Xlib internal compatibility for GTK 3's X11 backend. */
#ifndef _TRUEUNIX_X11_XLIBINT_H
#define _TRUEUNIX_X11_XLIBINT_H
#include <X11/Xlib.h>
#include <X11/Xmd.h>
#include <stdint.h>

#define X_Error 0
#define BadWindow 3
#define BadDrawable 9
#define xFalse 0
#define xTrue 1
#define IsUnmapped 0
#define IsUnviewable 1
#define IsViewable 2
#define cvtINT16toInt(v) ((int)(short)(v))

typedef struct {
    unsigned char type;
    unsigned char detail;
    unsigned short sequenceNumber;
    unsigned long resourceID;
} xGenericReply;

typedef struct {
    unsigned char type;
    unsigned char errorCode;
    unsigned short sequenceNumber;
    unsigned long resourceID;
    unsigned short minorCode;
    unsigned char majorCode;
    unsigned char pad;
} xError;

typedef struct {
    unsigned char type;
    unsigned char backingStore;
    unsigned short sequenceNumber;
    unsigned long length;
    VisualID visualID;
    unsigned short class;
    unsigned char bitGravity;
    unsigned char winGravity;
    unsigned long backingBitPlanes;
    unsigned long backingPixel;
    Bool saveUnder;
    Bool mapInstalled;
    unsigned char mapState;
    Bool override;
    Colormap colormap;
    unsigned long allEventMasks;
    unsigned long yourEventMask;
    unsigned short doNotPropagateMask;
    unsigned short pad;
} xGetWindowAttributesReply;

typedef struct {
    unsigned char type;
    unsigned char depth;
    unsigned short sequenceNumber;
    unsigned long length;
    Window root;
    short x, y;
    unsigned short width, height;
    unsigned short borderWidth;
    unsigned short pad1;
    unsigned long pad2;
    unsigned long pad3;
} xGetGeometryReply;

typedef struct {
    unsigned char type;
    unsigned char pad1;
    unsigned short sequenceNumber;
    unsigned long length;
    Window root, parent;
    unsigned short nChildren;
    unsigned short pad2;
    unsigned long pad3;
    unsigned long pad4;
    unsigned long pad5;
} xQueryTreeReply;

typedef struct {
    unsigned char type;
    unsigned char format;
    unsigned short sequenceNumber;
    unsigned long length;
    Atom propertyType;
    unsigned long bytesAfter;
    unsigned long nItems;
    unsigned long pad1;
    unsigned long pad2;
    unsigned long pad3;
} xGetPropertyReply;

typedef struct {
    unsigned char type;
    unsigned char pad1;
    unsigned char revertTo;
    unsigned short sequenceNumber;
    unsigned long length;
    Window focus;
    unsigned long padA;
    unsigned long padB;
    unsigned long pad3;
    unsigned long pad4;
    unsigned long pad5;
} xGetInputFocusReply;

typedef struct {
    unsigned char type;
    unsigned char pad1;
    unsigned short sequenceNumber;
    unsigned long length;
    Window owner;
    unsigned long padOwner;
    unsigned long pad3;
    unsigned long pad4;
    unsigned long pad5;
    unsigned long pad6;
} xGetSelectionOwnerReply;

typedef union {
    xGenericReply generic;
    xError error;
    xGetWindowAttributesReply getWindowAttributes;
    xGetGeometryReply getGeometry;
    xQueryTreeReply queryTree;
    xGetPropertyReply getProperty;
    xGetInputFocusReply getInputFocus;
    xGetSelectionOwnerReply getSelectionOwner;
} xReply;

typedef struct {
    unsigned char reqType;
    unsigned char data;
    unsigned short length;
} xReq;

void *_XGetRequest(Display *dpy, unsigned char type, unsigned int len);
void _XFlushRequest(Display *dpy);

typedef struct {
    unsigned char reqType;
    unsigned char pad;
    unsigned short length;
    unsigned long id;
} xResourceReq;

typedef struct {
    unsigned char reqType;
    unsigned char propagate;
    unsigned short length;
    unsigned long destination;
    unsigned long eventMask;
    unsigned char event[32];
} xSendEventReq;

typedef struct {
    unsigned char reqType;
    unsigned char delete;
    unsigned short length;
    unsigned long window;
    unsigned long property;
    unsigned long type;
    unsigned long longOffset;
    unsigned long longLength;
} xGetPropertyReq;

#define SIZEOF(x) sizeof(x)
#define LockDisplay(dpy) ((void)(dpy))
#define UnlockDisplay(dpy) _XFlushRequest(dpy)
#define SyncHandle() ((void)0)
#define X_SendEvent 25
#define X_GetInputFocus 43
#define X_GetProperty 20
#define X_QueryTree 15
#define X_GetGeometry 14
#define X_GetWindowAttributes 3
#define X_SetInputFocus 42
#define GetReq(name, req) ((req) = (x##name##Req *)_XGetRequest((dpy), X_##name, (unsigned int)(sizeof(x##name##Req) >> 2)))
#define GetEmptyReq(name, req) ((req) = (xReq *)_XGetRequest((dpy), X_##name, 1U))
#define GetResReq(name, idval, req) ((req) = (xResourceReq *)_XGetRequest((dpy), X_##name, (unsigned int)(sizeof(xResourceReq) >> 2)), (req)->id = (idval))

typedef struct xEvent {
    union {
        struct {
            unsigned char type;
            unsigned char detail;
            unsigned short sequenceNumber;
        } u;
        struct {
            unsigned char type;
            unsigned char detail;
            unsigned short sequenceNumber;
            Window window;
            union {
                struct {
                    unsigned char type;
                    unsigned char pad;
                    unsigned short pad1;
                    unsigned char bytes[20];
                } b;
                struct {
                    unsigned char type;
                    unsigned char pad;
                    unsigned short pad1;
                    short shorts0, shorts1, shorts2, shorts3, shorts4;
                    short shorts5, shorts6, shorts7, shorts8, shorts9;
                } s;
                struct {
                    unsigned char type;
                    unsigned char pad;
                    unsigned short pad1;
                    long longs0, longs1, longs2, longs3, longs4;
                } l;
            } u;
        } clientMessage;
        struct {
            unsigned char type;
            unsigned char detail;
            unsigned short sequenceNumber;
            Window root;
            Window event;
            Window child;
            long pad[5];
        } keyButtonPointer;
        unsigned char pad[32];
    } u;
} xEvent;

typedef struct _XAsyncHandler {
    struct _XAsyncHandler *next;
    Bool (*handler)(Display *dpy, xReply *rep, char *buf, int len, XPointer data);
    XPointer data;
} _XAsyncHandler;

typedef struct _XExtension {
    struct _XExtension *next;
    struct _XExtension *prev;
    XExtCodes codes;
    char *name;
} _XExtension;

#define RUNIX_EV_QUEUE_CAP 64

typedef struct {
    int width;
    int height;
    int depth;
    uint32_t root;
    uint32_t colormap;
    uint32_t white;
    uint32_t black;
    uint32_t visual;
    uint32_t max_req_len;
} XRunixScreen;

typedef struct {
    int shape_op;
    int shape_ev;
    int shape_err;
    int randr_op;
    int randr_ev;
    int randr_err;
    int render_op;
    int render_ev;
    int render_err;
    int ext_queried;
} XRunixExt;

typedef struct {
    uint8_t evq[RUNIX_EV_QUEUE_CAP][32];
    int ev_head;
    int ev_tail;
    int ev_count;
} XRunixQueue;

struct _XDisplay {
    unsigned long resource_mask;
    unsigned long last_request_read;
    unsigned long request;
    _XAsyncHandler *async_handlers;
    _XExtension *ext_procs;
    int fd;
    uint32_t id_base;
    uint32_t id_mask;
    uint32_t next_id;
    XRunixScreen scr;
    XRunixExt ext;
    XRunixQueue q;
    uint8_t *outbuf;
    uint32_t out_len;
    uint32_t out_cap;
};

Bool _XReply(Display *dpy, xReply *rep, int extra, Bool discard);
char *_XGetAsyncReply(Display *dpy, char *replbuf, xReply *rep, char *buf, int len, int extra, Bool discard);
char *_XGetAsyncData(Display *dpy, char *data, char *buf, int len, int skip, int datalen, int netbytes);
void _XEatData(Display *dpy, unsigned long n);
void _XRead32(Display *dpy, long *data, long len);
void _XDeqAsyncHandler(Display *dpy, _XAsyncHandler *handler);
#define DeqAsyncHandler(dpy, handler) do { \
    if ((dpy)->async_handlers == (handler)) \
        (dpy)->async_handlers = (handler)->next; \
    else \
        _XDeqAsyncHandler((dpy), (handler)); \
    } while (0)
typedef void (*XConnectionWatchProc)(Display *dpy, XPointer client_data, int fd, Bool opening, XPointer *watch_data);
Bool XAddConnectionWatch(Display *dpy, XConnectionWatchProc proc, XPointer client_data);
void XRemoveConnectionWatch(Display *dpy, XConnectionWatchProc proc, XPointer client_data);
Bool XIGetClientPointer(Display *dpy, Window win, int *deviceid);

#endif
