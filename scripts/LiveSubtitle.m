// Keep the embedded interpreter in the main application process so AppKit
// sees the bundle's identity. Resolve every path after the bundle is moved.
#import <Foundation/Foundation.h>
#include <Python.h>

static void check(PyStatus status) {
    if (PyStatus_Exception(status)) Py_ExitStatusException(status);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        NSString *resources = NSBundle.mainBundle.resourcePath;
        NSString *home = [resources stringByAppendingPathComponent:@"runtime"];
        NSString *entry = [resources stringByAppendingPathComponent:@"app/bundle_entry.py"];
        // Finder may start us with no locale. Both paths and subtitles need UTF-8.
        PyPreConfig preconfig;
        PyPreConfig_InitIsolatedConfig(&preconfig);
        preconfig.utf8_mode = 1;
        check(Py_PreInitialize(&preconfig));
        PyConfig config;
        PyConfig_InitIsolatedConfig(&config);
        config.write_bytecode = 0;
        config.site_import = 0;
        config.buffered_stdio = 0;
        config.parse_argv = 0;
        check(PyConfig_SetBytesArgv(&config, argc, argv));
        check(PyConfig_SetBytesString(&config, &config.home, home.fileSystemRepresentation));
        check(PyConfig_SetBytesString(&config, &config.run_filename, entry.fileSystemRepresentation));
        check(Py_InitializeFromConfig(&config));
        PyConfig_Clear(&config);
        return Py_RunMain();
    }
}
