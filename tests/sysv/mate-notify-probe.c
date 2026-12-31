/* ReUnix project code; not part of original AT&T Unix. */
/* Send one desktop notification through libnotify inside the guest session.
 * The guest has no notification daemon, so the show call is expected to
 * return an error; the probe reports the outcome and exits 0 so the caller
 * can verify no session component died while handling the failed request. */
#include <stdio.h>
#include <libnotify/notify.h>

int
main(void)
{
    NotifyNotification *notification;
    GError *error = NULL;

    if (!notify_init("reunix-notify-probe")) {
        printf("REUNIX_NOTIFY_INIT ok=0\n");
        return 1;
    }
    printf("REUNIX_NOTIFY_INIT ok=1\n");

    notification = notify_notification_new("ReUnix", "session notification test", NULL);
    if (notification == NULL) {
        printf("REUNIX_NOTIFY_NEW ok=0\n");
        return 1;
    }

    if (notify_notification_show(notification, &error)) {
        printf("REUNIX_NOTIFY_SHOW ok=1\n");
    } else {
        printf("REUNIX_NOTIFY_SHOW ok=0 error=%s\n",
               error != NULL ? error->message : "none");
        if (error != NULL)
            g_error_free(error);
    }

    g_object_unref(notification);
    notify_uninit();
    printf("REUNIX_NOTIFY_PROBE_DONE\n");
    return 0;
}
