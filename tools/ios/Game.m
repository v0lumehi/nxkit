#import <AVFAudio/AVFAudio.h>
#import <QuartzCore/CAMetalLayer.h>
#import <UIKit/UIKit.h>
#import <dispatch/dispatch.h>
#include <stdbool.h>
#include <stdint.h>

// The device runtime owns guest execution, GCKeyboard and GCController.
typedef struct NxkitPrepared NxkitPrepared;
typedef void (*LaunchError)(const char *message);
typedef void (*SceneAudio)(bool active);
extern NxkitPrepared *nxkit_prepare(const char *bundle, const char *home, LaunchError on_error);
extern bool nxkit_start(NxkitPrepared *prepared, void *layer, uint32_t maximum_fps,
                        LaunchError on_error, SceneAudio audio);
extern void nxkit_set_audio_active(bool active);
extern void nxkit_set_active(bool active);
extern bool nxkit_maps_gameplay_key(NSUInteger usage);

@interface GameView : UIView
@end

@implementation GameView
+ (Class)layerClass { return CAMetalLayer.class; }

- (void)layoutSubviews {
    [super layoutSubviews];
    CGFloat scale = self.window.screen.scale;
    if (scale > 0) {
        CAMetalLayer *layer = (CAMetalLayer *)self.layer;
        layer.contentsScale = scale;
        layer.drawableSize = CGSizeMake(self.bounds.size.width * scale, self.bounds.size.height * scale);
    }
}
@end

@interface GameApp : UIResponder <UIApplicationDelegate>
@property(nonatomic, strong) GameView *view;
@property(nonatomic, strong) UITextView *launchError;
@property(nonatomic) BOOL wantsAudio;
@property(nonatomic) BOOL interrupted;
@property(nonatomic) BOOL audioSessionActive;
@property(nonatomic) BOOL attempted;
@property(nonatomic) BOOL started;
@property(nonatomic, weak) UIWindowScene *activeScene;
@property(nonatomic) NxkitPrepared *prepared;
- (void)startIfActive;
- (void)updateAudio;
- (void)showLaunchError:(NSString *)reason;
@end

// Rust lends the error string only for this call, possibly on a worker thread.
static void launchError(const char *message) {
    @autoreleasepool {
        NSString *reason = [NSString stringWithUTF8String:message] ?: @"Unknown startup error.";
        dispatch_async(dispatch_get_main_queue(), ^{
            GameApp *app = (GameApp *)UIApplication.sharedApplication.delegate;
            [app showLaunchError:reason];
        });
    }
}

// The host reports effective scene activity on the main thread, including a guest stop.
static void sceneAudio(bool active) {
    GameApp *app = (GameApp *)UIApplication.sharedApplication.delegate;
    app.wantsAudio = active;
    [app updateAudio];
}

@implementation GameApp
- (BOOL)application:(UIApplication *)application didFinishLaunchingWithOptions:(NSDictionary *)options {
    [NSNotificationCenter.defaultCenter addObserver:self selector:@selector(audioInterrupted:)
        name:AVAudioSessionInterruptionNotification object:AVAudioSession.sharedInstance];
    return YES;
}

- (void)showLaunchError:(NSString *)reason {
    if (self.started) nxkit_set_active(false);
    self.started = NO;
    [self.view.window.rootViewController resignFirstResponder];
    UITextView *text = [[UITextView alloc] initWithFrame:CGRectZero];
    text.backgroundColor = UIColor.systemBackgroundColor;
    text.textColor = UIColor.labelColor;
    text.editable = NO;
    text.selectable = NO;
    text.font = [UIFont preferredFontForTextStyle:UIFontTextStyleBody];
    text.adjustsFontForContentSizeCategory = YES;
    text.textContainerInset = UIEdgeInsetsMake(24, 24, 24, 24);
    text.text = [NSString stringWithFormat:@"Could not start the game.\n\n%@", reason];
    self.launchError = text;
    self.view.window.rootViewController.view = text;
}

- (void)updateAudio {
    AVAudioSession *session = AVAudioSession.sharedInstance;
    NSError *error = nil;
    if (self.wantsAudio && !self.interrupted) {
        if (!self.audioSessionActive) {
            if (![session setCategory:AVAudioSessionCategoryAmbient error:&error] ||
                ![session setActive:YES error:&error]) {
                NSLog(@"nxkit-audio: %@", error.localizedDescription);
                return;
            }
            self.audioSessionActive = YES;
        }
        nxkit_set_audio_active(true);
    } else {
        if (self.started) nxkit_set_audio_active(false);
        if (self.audioSessionActive && ![session setActive:NO error:&error])
            NSLog(@"nxkit-audio: %@", error.localizedDescription);
        self.audioSessionActive = NO;
    }
}

// AVAudioSession delivers interruption notifications on the main thread.
- (void)audioInterrupted:(NSNotification *)note {
    NSNumber *type = note.userInfo[AVAudioSessionInterruptionTypeKey];
    if (type == nil) return;
    if (type.unsignedIntegerValue == AVAudioSessionInterruptionTypeBegan) {
        self.audioSessionActive = NO; // The system has already deactivated the session.
        self.interrupted = YES;
    } else if (type.unsignedIntegerValue == AVAudioSessionInterruptionTypeEnded) {
        // Gameplay audio can resume with the active scene. Background scenes stay silent.
        self.interrupted = NO;
    } else {
        return;
    }
    [self updateAudio];
}

- (void)startIfActive {
    UIWindowScene *scene = self.activeScene;
    if (scene == nil || self.view.window.windowScene != scene) return;
    if (self.prepared != NULL) {
        NxkitPrepared *prepared = self.prepared;
        self.prepared = NULL;
        self.started = nxkit_start(prepared, (__bridge void *)self.view.layer,
                                   (uint32_t)scene.screen.maximumFramesPerSecond, launchError, sceneAudio);
    }
    if (self.started) {
        nxkit_set_active(true);
        [self.view.window.rootViewController becomeFirstResponder];
    }
}
@end

// GCKeyboard supplies gameplay state. Consume its mapped key presses here so they don't fall
// through UIKit as unhandled keys. Keep the original route until release or cancellation.
@interface GameViewController : UIViewController
@end

@implementation GameViewController {
    NSMapTable<UIPress *, NSNumber *> *_handled;
}

- (BOOL)canBecomeFirstResponder {
    GameApp *app = (GameApp *)UIApplication.sharedApplication.delegate;
    return app.started && app.activeScene && self.viewIfLoaded == app.view &&
           self.viewIfLoaded.window.windowScene == app.activeScene;
}

- (NSSet<UIPress *> *)unhandledPresses:(NSSet<UIPress *> *)presses {
    NSMutableSet *remaining = [presses mutableCopy];
    for (UIPress *press in presses) {
        NSNumber *handled = [_handled objectForKey:press];
        if (handled == nil && press.phase == UIPressPhaseBegan && press.key &&
            self.isFirstResponder && self.canBecomeFirstResponder) {
            UIKey *key = press.key;
            // Caps Lock state and keypad origin do not turn a plain key into a shortcut.
            UIKeyModifierFlags plain = UIKeyModifierAlphaShift | UIKeyModifierNumericPad;
            BOOL modifier = key.keyCode == UIKeyboardHIDUsageKeyboardCapsLock ||
                (key.keyCode >= UIKeyboardHIDUsageKeyboardLeftControl &&
                 key.keyCode <= UIKeyboardHIDUsageKeyboardRightGUI);
            handled = @(!modifier && !(key.modifierFlags & ~plain) && nxkit_maps_gameplay_key(key.keyCode));
            if (_handled == nil) _handled = [NSMapTable weakToStrongObjectsMapTable];
            [_handled setObject:handled forKey:press];
        }
        if (handled.boolValue) [remaining removeObject:press];
        if (press.phase == UIPressPhaseEnded || press.phase == UIPressPhaseCancelled)
            [_handled removeObjectForKey:press];
    }
    return remaining;
}

- (void)pressesBegan:(NSSet<UIPress *> *)presses withEvent:(UIPressesEvent *)event {
    NSSet *rest = [self unhandledPresses:presses];
    if (rest.count) [super pressesBegan:rest withEvent:event];
}

- (void)pressesChanged:(NSSet<UIPress *> *)presses withEvent:(UIPressesEvent *)event {
    NSSet *rest = [self unhandledPresses:presses];
    if (rest.count) [super pressesChanged:rest withEvent:event];
}

- (void)pressesEnded:(NSSet<UIPress *> *)presses withEvent:(UIPressesEvent *)event {
    NSSet *rest = [self unhandledPresses:presses];
    if (rest.count) [super pressesEnded:rest withEvent:event];
}

- (void)pressesCancelled:(NSSet<UIPress *> *)presses withEvent:(UIPressesEvent *)event {
    NSSet *rest = [self unhandledPresses:presses];
    if (rest.count) [super pressesCancelled:rest withEvent:event];
}
@end

@interface GameScene : UIResponder <UIWindowSceneDelegate>
@property(nonatomic, strong) UIWindow *window;
@end

@implementation GameScene
- (void)scene:(UIScene *)scene willConnectToSession:(UISceneSession *)session
      options:(UISceneConnectionOptions *)options {
    UIWindowScene *display = (UIWindowScene *)scene;
    GameApp *app = (GameApp *)UIApplication.sharedApplication.delegate;
    self.window = [[UIWindow alloc] initWithWindowScene:display];
    if (app.view == nil) {
        app.view = [[GameView alloc] initWithFrame:self.window.bounds];
        app.view.userInteractionEnabled = NO;
    }
    UIViewController *controller = [[GameViewController alloc] init];
    controller.view = app.launchError ? (UIView *)app.launchError : app.view;
    self.window.rootViewController = controller;
    [self.window makeKeyAndVisible];
    [app.view layoutIfNeeded];
}

- (void)sceneWillEnterForeground:(UIScene *)scene {
    // A suspended app may never receive the end of an interruption. Retry at the next activation.
    GameApp *app = (GameApp *)UIApplication.sharedApplication.delegate;
    if (app.view.window.windowScene == scene) app.interrupted = NO;
}

- (void)sceneDidBecomeActive:(UIScene *)scene {
    GameApp *app = (GameApp *)UIApplication.sharedApplication.delegate;
    if (app.view.window.windowScene != scene) return;
    app.activeScene = (UIWindowScene *)scene;
    if (!app.attempted) {
        app.attempted = YES;
        NSString *run = [NSBundle.mainBundle.resourcePath stringByAppendingPathComponent:@"nxkit"];
        NSString *home = NSHomeDirectory();
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            @autoreleasepool {
                NxkitPrepared *game = nxkit_prepare(run.fileSystemRepresentation, home.fileSystemRepresentation, launchError);
                if (game != NULL) {
                    dispatch_async(dispatch_get_main_queue(), ^{
                        GameApp *current = (GameApp *)UIApplication.sharedApplication.delegate;
                        current.prepared = game;
                        [current startIfActive];
                    });
                }
            }
        });
    }
    [app startIfActive];
}

- (void)sceneWillResignActive:(UIScene *)scene {
    GameApp *app = (GameApp *)UIApplication.sharedApplication.delegate;
    if (app.activeScene != scene) return;
    app.activeScene = nil;
    if (app.started) nxkit_set_active(false);
}

- (void)sceneDidDisconnect:(UIScene *)scene {
    [self sceneWillResignActive:scene];
    self.window.rootViewController = nil;
    self.window = nil;
}
@end

int main(int argc, char **argv) {
    @autoreleasepool {
        return UIApplicationMain(argc, argv, nil, NSStringFromClass(GameApp.class));
    }
}
