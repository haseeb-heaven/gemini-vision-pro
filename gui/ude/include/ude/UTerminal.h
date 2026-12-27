/* ReUnix project code; not part of original AT&T Bell Labs Unix V7. */

#ifndef UDE_TERMINAL_WINDOW_H
#define UDE_TERMINAL_WINDOW_H

#include <stdbool.h>

#include "ude/ude_wm.h"

/* Terminal windows stay open after their shell exits, so allow enough
 * instances for an interactive desktop session with repeated launches. */
#define UDE_TERMINAL_WINDOW_CAPACITY 8

void ude_terminal_window_reset(void);
bool ude_terminal_window_open(ude_window_manager *manager, const char *working_directory);
bool ude_terminal_window_run_command(ude_window_manager *manager, const char *working_directory,
                                     const char *command);
int ude_terminal_window_pump_all(void);
int ude_terminal_window_count(void);

#endif
