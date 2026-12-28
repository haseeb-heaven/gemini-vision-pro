/* ReUnix project code; not part of original AT&T Bell Labs Unix V7. */

#include "ude/ude_platform.h"
#include "reunix/v7_devices.h"
#include "reunix/rtc_math.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <v7_auth.h>
#include <v7_sys.h>

#include <ude/ude_session_ipc.h>

static uint64_t monotonic_ms = 0;
static char active_user_name[32] = "dmr";

void reunix_v7_set_active_user(const char *username)
{
    if (username != NULL && username[0] != '\0') {
        snprintf(active_user_name, sizeof(active_user_name), "%s", username);
    }
}

static void set_error_message(char *error, size_t capacity, const char *message)
{
    if (error != NULL && capacity > 0) {
        snprintf(error, capacity, "%s", message != NULL ? message : "");
    }
}

const char *
ude_platform_name(void)
{
    return "ReUnix/x86";
}

uint64_t ude_platform_ticks_milliseconds(void)
{
    int32_t seconds = v7_time(NULL);
    if (seconds > 0) {
        return (uint64_t)seconds * 1000ULL;
    }
    return monotonic_ms;
}

void ude_platform_sleep_milliseconds(int milliseconds)
{
    volatile int spin = 0;
    int iterations = milliseconds > 0 ? milliseconds * 200 : 100;
    for (int i = 0; i < iterations; i++) {
        spin++;
    }
    monotonic_ms += (milliseconds > 0) ? (uint64_t)milliseconds : 1ULL;
}

static int reunix_tz_offset_minutes = 0; /* Canonical UTC unless /etc/reunix_tz overrides */
static bool reunix_tz_loaded = false;

int ude_platform_get_tz_offset(void)
{
    if (!reunix_tz_loaded) {
        char buf[32];
        size_t len = 0;
        char err[UDE_ERROR_CAPACITY] = {0};
        reunix_tz_loaded = true;
        if (ude_platform_read_file("/etc/reunix_tz", buf, sizeof(buf) - 1U, &len,
                                   err, sizeof(err))) {
            buf[len] = '\0';
            reunix_tz_offset_minutes = atoi(buf);
        }
    }
    return reunix_tz_offset_minutes;
}

void ude_platform_set_tz_offset(int offset_minutes)
{
    char buf[24];
    char err[UDE_ERROR_CAPACITY] = {0};
    int len;

    reunix_tz_offset_minutes = offset_minutes;
    reunix_tz_loaded = true;
    len = snprintf(buf, sizeof(buf), "%d\n", offset_minutes);
    if (len > 0) {
        (void)ude_platform_write_file("/etc/reunix_tz", buf, (size_t)len, err, sizeof(err));
    }
}

bool ude_platform_get_time_info(uint32_t *out_utc_epoch, bool *out_rtc_valid)
{
    static int32_t cached_v7_sec = -1;
    static uint32_t cached_utc = 0U;
    static bool cached_valid = false;
    int32_t cur_sec = v7_time(NULL);

    if (cur_sec == cached_v7_sec && cached_v7_sec >= 0) {
        if (out_utc_epoch != NULL) {
            *out_utc_epoch = cached_utc;
        }
        if (out_rtc_valid != NULL) {
            *out_rtc_valid = cached_valid;
        }
        return cached_valid;
    }

    int fb_fd = v7_open("/dev/fb0", V7_O_RDONLY);
    if (fb_fd >= 0) {
        struct reunix_time_info tinfo;
        memset(&tinfo, 0, sizeof(tinfo));
        int rc = v7_ioctl(fb_fd, REUNIX_FB_IOCTL_GET_TIME_INFO, &tinfo);
        v7_close(fb_fd);
        if (rc == 0) {
            cached_v7_sec = cur_sec;
            cached_utc = tinfo.utc_epoch;
            cached_valid = (tinfo.rtc_valid != 0U);
            if (out_utc_epoch != NULL) {
                *out_utc_epoch = cached_utc;
            }
            if (out_rtc_valid != NULL) {
                *out_rtc_valid = cached_valid;
            }
            return true;
        }
    }
    cached_v7_sec = cur_sec;
    cached_utc = cur_sec > 0 ? (uint32_t)cur_sec : 0U;
    cached_valid = (cur_sec > 0);
    if (out_utc_epoch != NULL) {
        *out_utc_epoch = cached_utc;
    }
    if (out_rtc_valid != NULL) {
        *out_rtc_valid = cached_valid;
    }
    return cached_valid;
}

void ude_platform_format_clock(char *buffer, size_t capacity)
{
    uint32_t utc_epoch = 0U;
    bool rtc_valid = false;
    struct reunix_calendar_time cal;

    if (buffer == NULL || capacity == 0) {
        return;
    }
    if (!ude_platform_get_time_info(&utc_epoch, &rtc_valid) || !rtc_valid) {
        snprintf(buffer, capacity, "RTC N/A");
        return;
    }
    reunix_epoch_to_calendar(utc_epoch, ude_platform_get_tz_offset(), &cal);
    snprintf(buffer, capacity, "%02d:%02d:%02d", cal.hour, cal.minute, cal.second);
}

bool ude_platform_get_working_directory(char *path, size_t capacity)
{
    if (path == NULL || capacity < 2) {
        return false;
    }
    snprintf(path, capacity, "/");
    return true;
}

bool ude_platform_get_home_directory(char *path, size_t capacity)
{
    struct reunix_account account;

    if (path == NULL || capacity < 2) {
        return false;
    }
    if (active_user_name[0] != '\0' &&
        reunix_find_account(active_user_name, &account) &&
        account.home[0] != '\0') {
        snprintf(path, capacity, "%s", account.home);
        return true;
    }
    snprintf(path, capacity, "/");
    return true;
}

bool ude_platform_join_path(char *destination, size_t capacity, const char *directory,
                       const char *name)
{
    size_t dir_len;
    if (destination == NULL || capacity == 0 || directory == NULL || name == NULL) {
        return false;
    }
    if (name[0] == '/') {
        snprintf(destination, capacity, "%s", name);
        return true;
    }
    dir_len = strlen(directory);
    if (dir_len == 0 || (dir_len == 1 && directory[0] == '/')) {
        snprintf(destination, capacity, "/%s", name);
    } else if (directory[dir_len - 1] == '/') {
        snprintf(destination, capacity, "%s%s", directory, name);
    } else {
        snprintf(destination, capacity, "%s/%s", directory, name);
    }
    return true;
}

bool ude_platform_parent_path(const char *path, char *destination, size_t capacity)
{
    const char *last_slash;
    size_t length;

    if (path == NULL || destination == NULL || capacity == 0) {
        return false;
    }
    if (strcmp(path, "/") == 0) {
        snprintf(destination, capacity, "/");
        return true;
    }
    last_slash = strrchr(path, '/');
    if (last_slash == NULL || last_slash == path) {
        snprintf(destination, capacity, "/");
        return true;
    }
    length = (size_t)(last_slash - path);
    if (length >= capacity) {
        length = capacity - 1;
    }
    memcpy(destination, path, length);
    destination[length] = '\0';
    return true;
}

bool ude_platform_is_simple_name(const char *name)
{
    if (name == NULL || name[0] == '\0') {
        return false;
    }
    if (strcmp(name, ".") == 0 || strcmp(name, "..") == 0) {
        return false;
    }
    return strchr(name, '/') == NULL;
}

int ude_platform_list_directory(const char *path, ude_directory_entry *entries, int capacity,
                            char *error, size_t error_capacity)
{
    int fd;
    struct v7_direct dir_entry;
    int count = 0;

    if (path == NULL || entries == NULL || capacity <= 0) {
        set_error_message(error, error_capacity, "invalid directory request");
        return -1;
    }

    fd = v7_open(path, V7_O_RDONLY);
    if (fd < 0) {
        set_error_message(error, error_capacity, "unable to open directory");
        return -1;
    }

    while (count < capacity && v7_read(fd, &dir_entry, sizeof(dir_entry)) == (int)sizeof(dir_entry)) {
        char name_buf[15];
        char full_path[UDE_PATH_CAPACITY];
        struct v7_stat st;
        ude_directory_entry *out;

        if (dir_entry.d_ino == 0) {
            continue;
        }
        memcpy(name_buf, dir_entry.d_name, 14);
        name_buf[14] = '\0';
        if (strcmp(name_buf, ".") == 0 || strcmp(name_buf, "..") == 0) {
            continue;
        }

        out = &entries[count];
        memset(out, 0, sizeof(*out));
        snprintf(out->name, sizeof(out->name), "%s", name_buf);
        out->inode = dir_entry.d_ino;

        ude_platform_join_path(full_path, sizeof(full_path), path, name_buf);
        if (v7_stat(full_path, &st) == 0) {
            uint16_t fmt = st.st_mode & V7_S_IFMT;
            out->mode = st.st_mode;
            out->size = (st.st_size >= 0) ? (uint32_t)st.st_size : 0U;
            out->is_directory = (fmt == V7_S_IFDIR);
            out->is_regular = (fmt == V7_S_IFREG);
            out->is_link = false;
        }
        count++;
    }

    v7_close(fd);
    return count;
}

bool ude_platform_get_path_information(const char *path, ude_path_information *information,
                                  char *error, size_t error_capacity)
{
    struct v7_stat st;
    const char *base;
    uint16_t fmt;

    if (path == NULL || information == NULL) {
        set_error_message(error, error_capacity, "invalid path");
        return false;
    }
    if (v7_stat(path, &st) < 0) {
        set_error_message(error, error_capacity, "stat failed");
        return false;
    }

    memset(information, 0, sizeof(*information));
    base = strrchr(path, '/');
    snprintf(information->name, sizeof(information->name), "%s",
             (base != NULL && base[1] != '\0') ? base + 1 : path);
    fmt = st.st_mode & V7_S_IFMT;
    information->inode = st.st_ino;
    information->mode = st.st_mode;
    information->size = (st.st_size >= 0) ? (uint32_t)st.st_size : 0U;
    information->owner_identifier = (uint32_t)st.st_uid;
    information->is_directory = (fmt == V7_S_IFDIR);
    information->is_regular = (fmt == V7_S_IFREG);
    information->is_link = false;
    return true;
}

bool ude_platform_create_directory(const char *path, char *error, size_t error_capacity)
{
    char dot[UDE_PATH_CAPACITY];
    char dotdot[UDE_PATH_CAPACITY];
    char parent[UDE_PATH_CAPACITY];
    const char *slash;

    if (path == NULL || path[0] == '\0') {
        set_error_message(error, error_capacity, "invalid directory path");
        return false;
    }
    if (v7_mknod(path, 0040777, 0) < 0) {
        set_error_message(error, error_capacity, "mkdir mknod failed");
        return false;
    }
    snprintf(dot, sizeof(dot), "%s/.", path);
    snprintf(dotdot, sizeof(dotdot), "%s/..", path);
    snprintf(parent, sizeof(parent), "%s", path);
    {
        size_t plen = strlen(parent);
        while (plen > 1U && parent[plen - 1U] == '/') {
            parent[--plen] = '\0';
        }
    }
    slash = strrchr(parent, '/');
    if (slash == NULL) {
        snprintf(parent, sizeof(parent), ".");
    } else if (slash == parent) {
        parent[1] = '\0';
    } else {
        parent[slash - parent] = '\0';
    }
    if (v7_link(path, dot) < 0 || v7_link(parent, dotdot) < 0) {
        (void)v7_unlink(dot);
        (void)v7_unlink(dotdot);
        (void)v7_unlink(path);
        set_error_message(error, error_capacity, "mkdir link failed");
        return false;
    }
    return true;
}

bool ude_platform_remove_file(const char *path, char *error, size_t error_capacity)
{
    if (path == NULL || v7_unlink(path) < 0) {
        set_error_message(error, error_capacity, "unlink failed");
        return false;
    }
    return true;
}

bool ude_platform_remove_directory(const char *path, char *error, size_t error_capacity)
{
    int fd;
    struct {
        uint16_t ino;
        char name[14];
    } entry;
    char dot[UDE_PATH_CAPACITY];
    char dotdot[UDE_PATH_CAPACITY];

    if (path == NULL || path[0] == '\0') {
        set_error_message(error, error_capacity, "invalid directory path");
        return false;
    }
    fd = v7_open(path, V7_O_RDONLY);
    if (fd < 0) {
        set_error_message(error, error_capacity, "rmdir open failed");
        return false;
    }
    while (v7_read(fd, &entry, sizeof(entry)) == (int)sizeof(entry)) {
        if (entry.ino == 0) {
            continue;
        }
        if (strncmp(entry.name, ".", 14) == 0 || strncmp(entry.name, "..", 14) == 0) {
            continue;
        }
        v7_close(fd);
        set_error_message(error, error_capacity, "directory not empty");
        return false;
    }
    v7_close(fd);

    snprintf(dot, sizeof(dot), "%s/.", path);
    snprintf(dotdot, sizeof(dotdot), "%s/..", path);
    (void)v7_unlink(dot);
    (void)v7_unlink(dotdot);
    if (v7_unlink(path) < 0) {
        set_error_message(error, error_capacity, "rmdir unlink failed");
        return false;
    }
    return true;
}

bool ude_platform_chmod_path(const char *path, int mode, char *error, size_t error_capacity)
{
    if (path == NULL || path[0] == '\0' || mode < 0 || mode > 0777) {
        set_error_message(error, error_capacity, "invalid chmod request");
        return false;
    }
    if (v7_chmod(path, mode) < 0) {
        set_error_message(error, error_capacity, "chmod failed");
        return false;
    }
    return true;
}

bool ude_platform_rename_path(const char *from_path, const char *to_path, char *error,
                         size_t error_capacity)
{
    if (from_path == NULL || to_path == NULL || from_path[0] == '\0' || to_path[0] == '\0') {
        set_error_message(error, error_capacity, "invalid rename path");
        return false;
    }
    (void)v7_unlink(to_path);
    if (v7_link(from_path, to_path) == 0) {
        if (v7_unlink(from_path) == 0) {
            return true;
        }
        (void)v7_unlink(to_path);
    }
    if (!ude_platform_copy_file(from_path, to_path, error, error_capacity)) {
        return false;
    }
    if (v7_unlink(from_path) < 0) {
        set_error_message(error, error_capacity, "rename unlink source failed");
        return false;
    }
    return true;
}

bool ude_platform_copy_file(const char *from_path, const char *to_path, char *error,
                       size_t error_capacity)
{
    int src_fd;
    int dst_fd;
    char buffer[512];
    int nread;

    src_fd = v7_open(from_path, V7_O_RDONLY);
    if (src_fd < 0) {
        set_error_message(error, error_capacity, "cannot open source file");
        return false;
    }
    dst_fd = v7_creat(to_path, 0644);
    if (dst_fd < 0) {
        v7_close(src_fd);
        set_error_message(error, error_capacity, "cannot create destination file");
        return false;
    }
    while ((nread = v7_read(src_fd, buffer, sizeof(buffer))) > 0) {
        if (v7_write(dst_fd, buffer, (size_t)nread) != nread) {
            v7_close(src_fd);
            v7_close(dst_fd);
            set_error_message(error, error_capacity, "write failed");
            return false;
        }
    }
    v7_close(src_fd);
    v7_close(dst_fd);
    return nread >= 0;
}

bool ude_platform_spawn_shell(ude_process *process, const char *working_directory, char *error,
                         size_t error_capacity)
{
    int stdin_pipe[2];
    int stdout_pipe[2];
    int pid;

    if (process == NULL) {
        set_error_message(error, error_capacity, "invalid process struct");
        return false;
    }
    memset(process, 0, sizeof(*process));
    process->identifier = -1;
    process->input_descriptor = -1;
    process->output_descriptor = -1;

    if (v7_pipe(stdin_pipe) < 0) {
        set_error_message(error, error_capacity, "stdin pipe failed");
        return false;
    }
    if (v7_pipe(stdout_pipe) < 0) {
        v7_close(stdin_pipe[0]);
        v7_close(stdin_pipe[1]);
        set_error_message(error, error_capacity, "stdout pipe failed");
        return false;
    }

    pid = v7_fork();
    if (pid < 0) {
        v7_close(stdin_pipe[0]);
        v7_close(stdin_pipe[1]);
        v7_close(stdout_pipe[0]);
        v7_close(stdout_pipe[1]);
        set_error_message(error, error_capacity, "fork failed");
        return false;
    }

    if (pid == 0) {
        static char ps1_env[64];
        static char *shell_argv[] = {"sh", "-i", NULL};
        static char *shell_envp[] = {
            "PATH=/bin:/usr/bin",
            "HOME=/",
            ps1_env,
            "TERM=vt100",
            NULL
        };

        snprintf(ps1_env, sizeof(ps1_env), "PS1=%s@ReUnix:%s ", active_user_name,
                 strcmp(active_user_name, "root") == 0 ? "#" : "~$");

        v7_close(stdin_pipe[1]);
        v7_close(stdout_pipe[0]);
        /* A spawned shell must not keep the session auth pipe open, or the
         * session manager never sees EOF after the desktop exits. */
        if (reunix_session_auth_fd >= 0) {
            v7_close(reunix_session_auth_fd);
        }
        if (reunix_session_reply_fd >= 0) {
            v7_close(reunix_session_reply_fd);
        }

        v7_close(0);
        v7_dup(stdin_pipe[0]);
        v7_close(1);
        v7_dup(stdout_pipe[1]);
        v7_close(2);
        v7_dup(stdout_pipe[1]);

        v7_close(stdin_pipe[0]);
        v7_close(stdout_pipe[1]);

        if (working_directory != NULL && working_directory[0] != '\0') {
            v7_chdir(working_directory);
        }
        v7_execve("/bin/sh", shell_argv, shell_envp);
        v7_exit(127);
    }

    v7_close(stdin_pipe[0]);
    v7_close(stdout_pipe[1]);

    process->identifier = pid;
    process->input_descriptor = stdin_pipe[1];
    process->output_descriptor = stdout_pipe[0];
    process->alive = true;
    process->exit_status = 0;
    return true;
}

bool ude_platform_spawn_shell_pty(ude_process *process, const char *working_directory,
                                  char *error, size_t error_capacity)
{
    static const char *const master_paths[4] = {
        "/dev/ptym0", "/dev/ptym1", "/dev/ptym2", "/dev/ptym3"
    };
    char slave_path[16];
    char ps1_env[64];
    char *shell_argv[] = {"sh", "-i", NULL};
    char *shell_envp[] = {
        "PATH=/bin:/usr/bin",
        "HOME=/",
        ps1_env,
        "TERM=vt100",
        NULL
    };
    int master = -1;
    int slot = -1;
    int pid;

    if (process == NULL) {
        set_error_message(error, error_capacity, "invalid process struct");
        return false;
    }
    memset(process, 0, sizeof(*process));
    process->identifier = -1;
    process->input_descriptor = -1;
    process->output_descriptor = -1;

    for (int index = 0; index < 4; index++) {
        master = v7_open(master_paths[index], V7_O_RDWR);
        if (master >= 0) {
            slot = index;
            break;
        }
    }
    if (master < 0) {
        return ude_platform_spawn_shell(process, working_directory, error, error_capacity);
    }

    snprintf(ps1_env, sizeof(ps1_env), "PS1=%s@ReUnix:%s ", active_user_name,
             strcmp(active_user_name, "root") == 0 ? "#" : "~$");

    pid = v7_fork();
    if (pid < 0) {
        v7_close(master);
        set_error_message(error, error_capacity, "fork failed");
        return false;
    }
    if (pid == 0) {
        int slave;

        v7_close(master);
        if (reunix_session_auth_fd >= 0) {
            v7_close(reunix_session_auth_fd);
        }
        if (reunix_session_reply_fd >= 0) {
            v7_close(reunix_session_reply_fd);
        }
        snprintf(slave_path, sizeof(slave_path), "/dev/ptys%d", slot);
        slave = v7_open(slave_path, V7_O_RDWR);
        if (slave < 0) {
            v7_exit(126);
        }
        v7_close(0);
        v7_dup(slave);
        v7_close(1);
        v7_dup(slave);
        v7_close(2);
        v7_dup(slave);
        if (slave > 2) {
            v7_close(slave);
        }
        if (working_directory != NULL && working_directory[0] != '\0') {
            v7_chdir(working_directory);
        }
        v7_execve("/bin/sh", shell_argv, shell_envp);
        v7_exit(127);
    }

    process->identifier = pid;
    process->input_descriptor = master;
    process->output_descriptor = master;
    process->alive = true;
    process->is_pty = true;
    process->exit_status = 0;
    return true;
}

bool ude_platform_process_is_pty(const ude_process *process)
{
    return process != NULL && process->is_pty;
}

static void run_command_append(char *output, size_t capacity, size_t *total, const char *data,
                               int bytes)
{
    size_t copy = (size_t)bytes;

    if (*total + copy >= capacity) {
        copy = capacity - *total - 1U;
    }
    if (copy == 0U) {
        return;
    }
    memcpy(output + *total, data, copy);
    *total += copy;
    output[*total] = '\0';
}

static void run_command_collect(ude_process *process, char *output, size_t capacity,
                                size_t *total)
{
    char buffer[256];
    int attempts = 600;

    while (attempts-- > 0) {
        int bytes = ude_platform_process_read(process, buffer, sizeof(buffer));
        bool done = false;

        if (bytes > 0) {
            run_command_append(output, capacity, total, buffer, bytes);
            done = strstr(output, "__UDE_CMD_DONE__") != NULL || *total + 1U >= capacity;
        } else {
            ude_platform_sleep_milliseconds(2);
        }
        if (done) {
            break;
        }
    }
}

bool ude_platform_run_command(const char *command, char *output, size_t capacity)
{
    ude_process process;
    char err[UDE_ERROR_CAPACITY] = {0};
    char line[192];
    size_t total = 0;
    char *done;

    if (output == NULL || capacity == 0) {
        return false;
    }
    output[0] = '\0';
    if (command == NULL || command[0] == '\0') {
        return false;
    }
    if (!ude_platform_spawn_shell(&process, "/", err, sizeof(err))) {
        snprintf(output, capacity, "%s", err);
        return false;
    }
    snprintf(line, sizeof(line), "(%s) 2>&1; echo __UDE_CMD_DONE__\n", command);
    if (ude_platform_process_write(&process, line, strlen(line)) < 0) {
        ude_platform_process_close(&process);
        return false;
    }
    run_command_collect(&process, output, capacity, &total);
    ude_platform_process_close(&process);

    done = strstr(output, "__UDE_CMD_DONE__");
    if (done != NULL) {
        *done = '\0';
    }
    while (total > 0U && (output[total - 1U] == '\n' || output[total - 1U] == '\r')) {
        output[--total] = '\0';
    }
    return true;
}

bool ude_platform_write_ppm_scaled(const char *path, const ude_ppm_surface *surface, char *error,
                                   size_t error_capacity)
{
    char header[64];
    int header_len;
    int out_width;
    int out_height;
    int fd;
    unsigned char row_buffer[320 * 3];
    const uint8_t *rgb;
    int width;
    int height;
    int pitch;
    int bytes_per_pixel;
    int scale;

    if (path == NULL || surface == NULL || surface->pixels == NULL ||
        surface->width <= 0 || surface->height <= 0 ||
        (surface->bytes_per_pixel != 2 && surface->bytes_per_pixel != 3) ||
        surface->pitch < surface->width * surface->bytes_per_pixel || surface->scale < 1) {
        set_error_message(error, error_capacity, "invalid ppm request");
        return false;
    }
    rgb = surface->pixels;
    width = surface->width;
    height = surface->height;
    pitch = surface->pitch;
    bytes_per_pixel = surface->bytes_per_pixel;
    scale = surface->scale;
    out_width = width / scale;
    out_height = height / scale;
    if (out_width <= 0 || out_height <= 0 || out_width > 320) {
        set_error_message(error, error_capacity, "invalid ppm size");
        return false;
    }
    fd = v7_creat(path, 0644);
    if (fd < 0) {
        set_error_message(error, error_capacity, "cannot create screenshot file");
        return false;
    }
    header_len = snprintf(header, sizeof(header), "P6\n%d %d\n255\n", out_width, out_height);
    if (header_len <= 0 || v7_write(fd, header, header_len) != header_len) {
        v7_close(fd);
        set_error_message(error, error_capacity, "write failed");
        return false;
    }
    for (int out_y = 0; out_y < out_height; out_y++) {
        const uint8_t *src = rgb + (size_t)(out_y * scale) * (size_t)pitch;
        int written_total = 0;
        int row_bytes = out_width * 3;

        for (int out_x = 0; out_x < out_width; out_x++) {
            const uint8_t *pixel = src + (size_t)(out_x * scale) * (size_t)bytes_per_pixel;

            if (bytes_per_pixel == 2) {
                uint32_t value = (uint32_t)pixel[0] | ((uint32_t)pixel[1] << 8);
                uint32_t red = (value >> 11) & 0x1fU;
                uint32_t green = (value >> 5) & 0x3fU;
                uint32_t blue = value & 0x1fU;

                row_buffer[out_x * 3 + 0] = (uint8_t)((red << 3) | (red >> 2));
                row_buffer[out_x * 3 + 1] = (uint8_t)((green << 2) | (green >> 4));
                row_buffer[out_x * 3 + 2] = (uint8_t)((blue << 3) | (blue >> 2));
            } else {
                row_buffer[out_x * 3 + 0] = pixel[0];
                row_buffer[out_x * 3 + 1] = pixel[1];
                row_buffer[out_x * 3 + 2] = pixel[2];
            }
        }
        while (written_total < row_bytes) {
            int written = v7_write(fd, (const char *)row_buffer + written_total,
                                   row_bytes - written_total);
            if (written <= 0) {
                v7_close(fd);
                set_error_message(error, error_capacity, "write failed");
                return false;
            }
            written_total += written;
        }
    }
    v7_close(fd);
    (void)v7_sync();
    return true;
}

bool ude_platform_write_ppm(const char *path, const uint8_t *rgb, int width, int height, int pitch,
                            char *error, size_t error_capacity)
{
    ude_ppm_surface surface;

    surface.pixels = rgb;
    surface.width = width;
    surface.height = height;
    surface.pitch = pitch;
    surface.bytes_per_pixel = 3;
    surface.scale = 1;
    return ude_platform_write_ppm_scaled(path, &surface, error, error_capacity);
}

bool ude_platform_http_get(const char *host, int port, const char *path, char *response,
                           size_t capacity, char *error, size_t error_capacity)
{
    struct v7_sock_req req;
    struct v7_pollfd pfd;
    char request[256];
    int request_len;
    int fd;
    size_t total = 0;
    int idle_loops = 0;

    if (host == NULL || host[0] == '\0' || path == NULL || response == NULL || capacity < 2U) {
        set_error_message(error, error_capacity, "invalid http request");
        return false;
    }
    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_SOCKET;
    req.a0 = V7_AF_INET;
    req.a1 = V7_SOCK_STREAM;
    req.a2 = 0;
    fd = v7_socketcall(&req);
    if (fd < 0) {
        set_error_message(error, error_capacity, "socket() failed");
        return false;
    }
    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_CONNECT;
    req.a0 = fd;
    snprintf(req.path, sizeof(req.path), "net:%s:%d", host, port);
    if (v7_socketcall(&req) < 0) {
        v7_close(fd);
        set_error_message(error, error_capacity, "network unreachable or connection refused");
        return false;
    }
    request_len = snprintf(request, sizeof(request),
                           "GET %s HTTP/1.0\r\nHost: %s\r\n\r\n", path, host);
    if (request_len <= 0) {
        v7_close(fd);
        set_error_message(error, error_capacity, "request build failed");
        return false;
    }
    memset(&req, 0, sizeof(req));
    req.op = V7_SOCKOP_SEND;
    req.a0 = fd;
    req.a1 = request_len;
    req.a2 = 0;
    req.buf = request;
    if (v7_socketcall(&req) < 0) {
        v7_close(fd);
        set_error_message(error, error_capacity, "send failed");
        return false;
    }
    response[0] = '\0';
    while (total + 1U < capacity && idle_loops < 40) {
        pfd.fd = fd;
        pfd.events = V7_POLLIN;
        pfd.revents = 0;
        if (v7_poll(&pfd, 1, 250) <= 0) {
            idle_loops++;
            continue;
        }
        memset(&req, 0, sizeof(req));
        req.op = V7_SOCKOP_RECV;
        req.a0 = fd;
        req.a1 = (int32_t)(capacity - 1U - total);
        req.a2 = 0;
        req.buf = response + total;
        {
            int got = v7_socketcall(&req);
            if (got <= 0) {
                if (got == 0) {
                    break;
                }
                idle_loops++;
                continue;
            }
            total += (size_t)got;
            response[total] = '\0';
            idle_loops = 0;
        }
    }
    v7_close(fd);
    if (total == 0U) {
        set_error_message(error, error_capacity, "empty response from server");
        return false;
    }
    return true;
}

int ude_platform_get_mounts(ude_mount_info *mounts, int capacity)
{
    int fb_fd;
    struct reunix_mount_table table;
    int count;

    if (mounts == NULL || capacity <= 0) {
        return 0;
    }
    fb_fd = v7_open("/dev/fb0", V7_O_RDONLY);
    if (fb_fd < 0) {
        return 0;
    }
    memset(&table, 0, sizeof(table));
    if (v7_ioctl(fb_fd, REUNIX_FB_IOCTL_GET_MOUNTS, &table) != 0) {
        v7_close(fb_fd);
        return 0;
    }
    v7_close(fb_fd);

    count = (int)table.count;
    if (count > capacity) {
        count = capacity;
    }
    if (count > REUNIX_MOUNT_TABLE_CAP) {
        count = REUNIX_MOUNT_TABLE_CAP;
    }
    for (int index = 0; index < count; index++) {
        const struct reunix_mount_entry *entry = &table.entries[index];
        char pack[8];
        char name[8];
        int pack_len = 0;
        int name_len = 0;

        memset(&mounts[index], 0, sizeof(mounts[index]));
        for (int i = 0; i < 6; i++) {
            char ch = entry->fpack[i];
            if (ch >= 32 && ch < 127 && pack_len < 6) {
                pack[pack_len++] = ch;
            }
            ch = entry->fname[i];
            if (ch >= 32 && ch < 127 && name_len < 6) {
                name[name_len++] = ch;
            }
        }
        pack[pack_len] = '\0';
        name[name_len] = '\0';
        if (pack_len == 0) {
            snprintf(pack, sizeof(pack), "%d", index);
        }
        if (name_len == 0) {
            snprintf(name, sizeof(name), "mnt%d", index);
        }
        snprintf(mounts[index].device, sizeof(mounts[index].device), "/dev/hd0%s", pack);
        snprintf(mounts[index].directory, sizeof(mounts[index].directory), "/%s", name);
        mounts[index].total_blocks = entry->total_blocks;
        mounts[index].free_blocks = entry->free_blocks;
        mounts[index].inode_blocks = entry->inode_blocks;
        mounts[index].free_inodes = entry->free_inodes;
        mounts[index].readonly = entry->readonly != 0U;
    }
    return count;
}

bool ude_platform_get_display_info(ude_display_info *information)
{
    int fb_fd;
    struct reunix_fb_info info;

    if (information == NULL) {
        return false;
    }
    memset(information, 0, sizeof(*information));
    fb_fd = v7_open("/dev/fb0", V7_O_RDONLY);
    if (fb_fd < 0) {
        return false;
    }
    memset(&info, 0, sizeof(info));
    if (v7_ioctl(fb_fd, REUNIX_FB_IOCTL_GET_INFO, &info) != 0) {
        v7_close(fb_fd);
        return false;
    }
    v7_close(fb_fd);
    information->width = (int)info.width;
    information->height = (int)info.height;
    information->bits_per_pixel = (int)info.bpp;
    information->physical_address = (uint64_t)info.phys_addr;
    return info.width > 0 && info.height > 0;
}

int ude_platform_process_read(ude_process *process, char *buffer, size_t capacity)
{
    struct v7_stat st;
    size_t to_read;
    int nread;

    if (process == NULL || !process->alive || process->output_descriptor < 0 ||
        buffer == NULL || capacity == 0) {
        return 0;
    }

    if (process->is_pty) {
        struct v7_pollfd pfd;
        int ready;

        pfd.fd = process->output_descriptor;
        pfd.events = V7_POLLIN;
        pfd.revents = 0;
        ready = v7_poll(&pfd, 1, 0);
        if (ready <= 0 || (pfd.revents & (V7_POLLIN | V7_POLLHUP)) == 0) {
            return 0;
        }
        to_read = capacity > 1024U ? 1024U : capacity;
        nread = v7_read(process->output_descriptor, buffer, (int)to_read);
        return nread > 0 ? nread : 0;
    }

    /* Check pipe byte count via fstat() so the GUI event loop never blocks. */
    if (v7_fstat(process->output_descriptor, &st) < 0 || st.st_size <= 0) {
        return 0;
    }

    to_read = (size_t)st.st_size;
    if (to_read > capacity) {
        to_read = capacity;
    }
    nread = v7_read(process->output_descriptor, buffer, to_read);
    if (nread <= 0) {
        return 0;
    }
    return nread;
}

int ude_platform_process_write(ude_process *process, const char *buffer, size_t length)
{
    if (process == NULL || !process->alive || process->input_descriptor < 0 ||
        buffer == NULL || length == 0) {
        return -1;
    }
    return v7_write(process->input_descriptor, buffer, length);
}

bool ude_platform_process_alive(ude_process *process)
{
    if (process == NULL) {
        return false;
    }
    return process->alive;
}

void ude_platform_process_close(ude_process *process)
{
    if (process == NULL) {
        return;
    }
    if (process->input_descriptor >= 0) {
        v7_close(process->input_descriptor);
        process->input_descriptor = -1;
    }
    if (process->output_descriptor >= 0) {
        v7_close(process->output_descriptor);
        process->output_descriptor = -1;
    }
    if (process->identifier > 0 && process->alive) {
        int status = 0;
        v7_kill(process->identifier, 9);
        v7_wait(&status);
        process->exit_status = status;
    }
    process->alive = false;
}

bool ude_platform_get_system_information(ude_system_information *information)
{
    int fb_fd;
    struct reunix_mem_info minfo;

    if (information == NULL) {
        return false;
    }
    memset(information, 0, sizeof(*information));
    snprintf(information->system_name, sizeof(information->system_name), "ReUnix");
    snprintf(information->release, sizeof(information->release), "0.0.2 (AT&T Bell Labs Unix)");
    snprintf(information->machine, sizeof(information->machine), "i386");
    snprintf(information->login_name, sizeof(information->login_name), "%s", active_user_name);
    information->user_identifier = (uint32_t)v7_getuid();

    fb_fd = v7_open("/dev/fb0", V7_O_RDONLY);
    if (fb_fd >= 0) {
        memset(&minfo, 0, sizeof(minfo));
        if (v7_ioctl(fb_fd, REUNIX_FB_IOCTL_GET_MEM_INFO, &minfo) == 0 && minfo.page_size > 0U) {
            information->detected_memory_bytes =
                (uint64_t)minfo.detected_pages * (uint64_t)minfo.page_size;
            information->total_memory_bytes =
                (uint64_t)minfo.usable_pages * (uint64_t)minfo.page_size;
            information->free_memory_bytes =
                (uint64_t)minfo.free_pages * (uint64_t)minfo.page_size;
            information->used_memory_bytes =
                (uint64_t)minfo.used_pages * (uint64_t)minfo.page_size;
            information->reserved_memory_bytes =
                (uint64_t)minfo.reserved_pages * (uint64_t)minfo.page_size;
            information->memory_stats_available = true;
        }
        v7_close(fb_fd);
    }
    return true;
}

bool ude_platform_read_file(const char *path, char *buffer, size_t capacity, size_t *out_length,
                       char *error, size_t error_capacity)
{
    int fd;
    size_t total = 0;
    ude_path_information info;
    char probe_error[UDE_ERROR_CAPACITY];

    if (path == NULL || buffer == NULL || capacity == 0) {
        set_error_message(error, error_capacity, "invalid read request");
        return false;
    }
    /* Never read from directories, ttys, pipes or other special files: a
     * blocking read on a terminal device would freeze the whole desktop
     * because UDE is a single process. Only regular files are safe. */
    if (ude_platform_get_path_information(path, &info, probe_error, sizeof(probe_error)) &&
        (info.is_directory || (!info.is_regular && !info.is_link))) {
        set_error_message(error, error_capacity,
                          info.is_directory ? "is a directory" : "not a regular file");
        return false;
    }
    fd = v7_open(path, V7_O_RDONLY);
    if (fd < 0) {
        set_error_message(error, error_capacity, "cannot open file");
        return false;
    }
    while (total + 1U < capacity) {
        int nread = v7_read(fd, buffer + total, capacity - 1U - total);
        if (nread < 0) {
            set_error_message(error, error_capacity, "read failed");
            v7_close(fd);
            return false;
        }
        if (nread == 0) {
            break;
        }
        total += (size_t)nread;
    }
    buffer[total] = '\0';
    v7_close(fd);
    if (out_length != NULL) {
        *out_length = total;
    }
    return true;
}

bool ude_platform_write_file(const char *path, const char *data, size_t length, char *error,
                        size_t error_capacity)
{
    int fd;
    size_t offset = 0;

    if (path == NULL || (data == NULL && length > 0)) {
        set_error_message(error, error_capacity, "invalid write request");
        return false;
    }
    fd = v7_creat(path, 0644);
    if (fd < 0) {
        set_error_message(error, error_capacity, "cannot create file");
        return false;
    }
    while (offset < length) {
        int written = v7_write(fd, data + offset, length - offset);
        if (written <= 0) {
            set_error_message(error, error_capacity, "write failed");
            v7_close(fd);
            return false;
        }
        offset += (size_t)written;
    }
    v7_close(fd);
    return true;
}
