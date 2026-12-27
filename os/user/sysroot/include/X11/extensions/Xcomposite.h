/* ReUnix project code; not part of original Research Unix V7. */
#ifndef _TRUEUNIX_X11_EXTENSIONS_XCOMPOSITE_H
#define _TRUEUNIX_X11_EXTENSIONS_XCOMPOSITE_H
#include <X11/Xlib.h>
Bool XCompositeQueryExtension(Display *display, int *event_base, int *error_base);
void XCompositeQueryVersion(Display *display, int *major, int *minor);
void XCompositeRedirectWindow(Display *display, Window window, int update);
void XCompositeRedirectSubwindows(Display *display, Window window, int update);
void XCompositeUnredirectWindow(Display *display, Window window, int update);
void XCompositeUnredirectSubwindows(Display *display, Window window, int update);
Pixmap XCompositeNameWindowPixmap(Display *display, Window window);
Window XCompositeGetOverlayWindow(Display *display, Window window);
void XCompositeReleaseOverlayWindow(Display *display, Window window);
#endif
