//! Native asset producer for the private snapshot made by tools/ios/build-assets.sh.
mod guest;
mod shaders;

use nxb_pyjson::Value;
use nxkit_host::{Game, graphics::Graphics};
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn device_manifest(source: &str) -> Result<String> {
    let mut manifest = nxb_pyjson::parse(source)?;
    if manifest.get("dylib").and_then(Value::as_str) != Some("nxgame.dylib") {
        return Err("unexpected game library path".into());
    }
    manifest.set("dylib", Value::str("../Frameworks/NxGame.framework/NxGame"));
    let mut text = nxb_pyjson::dumps_indent(&manifest, 1);
    text.push('\n');
    Ok(text)
}

fn produce(run: &Path, work: &Path, out: &Path) -> Result<()> {
    let source = fs::read_to_string(run.join("game.json"))?;
    let game = Game::parse(run, &source)?;
    if game.graphics != Graphics::Nvn {
        return Err("expected one nxb NVN game".into());
    }
    let manifest = device_manifest(&source)?;
    for module in &game.modules {
        let expected = format!("modules/{}.bin", module.name);
        if module.name.is_empty()
            || !module
                .name
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_')
            || module.image != Path::new(&expected)
        {
            return Err(format!("unexpected nxb module image for {}", module.name).into());
        }
    }
    let plan = shaders::Plan::read(run)?;
    guest::build(&game, work, &out.join("NxGame.framework/NxGame"))?;
    plan.build(work, &out.join("shaders"))?;
    fs::write(out.join("game.json"), manifest)?;
    Ok(())
}

fn main() -> ExitCode {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [run, work, output] = args.as_slice() else {
        eprintln!("use tools/ios/build-assets.sh Game.app new-device-directory");
        return ExitCode::FAILURE;
    };
    match produce(run, work, output) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("ios-assets: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_manifest_changes_only_the_library_path() -> Result<()> {
        let source = r#"{"dylib":"nxgame.dylib","version":"1.8d.310c","engine":{"family":null},"original":"nxgame.dylib"}"#;
        let mut output = nxb_pyjson::parse(&device_manifest(source)?)?;
        assert_eq!(
            output.get("dylib").and_then(Value::as_str),
            Some("../Frameworks/NxGame.framework/NxGame")
        );
        output.set("dylib", Value::str("nxgame.dylib"));
        assert_eq!(output, nxb_pyjson::parse(source)?);
        assert!(device_manifest(&source.replace("nxgame.dylib", "other.dylib")).is_err());
        Ok(())
    }
}
