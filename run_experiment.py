# run_experiment.py
# Edited: only small additions (imports, CLI flags, and a tiny env-factory wrapper)
from pathlib import Path
import sys
import argparse
import ray
from functools import partial

import numpy as np
import torch
import pickle
import shutil

from rl.algos.ppo import PPO
from rl.envs.wrappers import SymmetricEnv  # existing symmetry wrapper (repo)
from envs.wrappers import ActionSmoothingWrapper  # <-- NEW local wrapper
from utils.action_smoother import HCSmoother       # <-- NEW smoother

def import_env(env_name_str):
    if env_name_str=='jvrc_walk':
        from envs.jvrc import JvrcWalkEnv as Env
    elif env_name_str=='jvrc_step':
        from envs.jvrc import JvrcStepEnv as Env
    elif env_name_str=='h1':
        from envs.h1 import H1Env as Env
    else:
        raise Exception("Check env name!")
    return Env

def run_experiment(args):
    # import the correct environment
    Env = import_env(args.env)

    # base env factory
    env_fn = partial(Env, path_to_yaml=args.yaml)

    # probe once (for symmetry metadata)
    _env = env_fn()
    if not args.no_mirror:
        try:
            print("Wrapping in SymmetricEnv.")
            env_fn = partial(SymmetricEnv, env_fn,
                             mirrored_obs=_env.robot.mirrored_obs,
                             mirrored_act=_env.robot.mirrored_acts,
                             clock_inds=_env.robot.clock_inds)
        except AttributeError as e:
            print("Warning! Cannot use SymmetricEnv.", e)
    _env.close()

    # ---- HC/T+H smoothing wrapper (Option A, detached) ----
    def make_env_with_smoothing():
        env = env_fn()
        if args.smooth == "hc":
            act_dim = int(env.action_space.shape[0])
            smoother = HCSmoother(
                action_dim=act_dim,
                W=args.smooth_w,
                p=2,
                gamma=args.smooth_gamma,
                delta=args.smooth_delta,
                rho=args.smooth_cap_rho,
                cap_c=args.smooth_cap_c,
                adaptive=(not args.smooth_no_adapt),
                eta=args.smooth_eta,
                sigma2=args.smooth_sigma2,
                ema_alpha=args.smooth_ema_alpha,
            )
            env = ActionSmoothingWrapper(env, smoother)
        return env
    # -------------------------------------------------------

    # Parallelism
    if not ray.is_initialized():
        ray.init(num_cpus=args.num_procs)

    # dump hyperparameters
    Path.mkdir(args.logdir, parents=True, exist_ok=True)
    pkl_path = Path(args.logdir, "experiment.pkl")
    with open(pkl_path, 'wb') as f:
        pickle.dump(args, f)

    # copy config file
    if args.yaml:
        config_out_path = Path(args.logdir, "config.yaml")
        shutil.copyfile(args.yaml, config_out_path)

    algo = PPO(make_env_with_smoothing, args)
    algo.train(make_env_with_smoothing, args.n_itr)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    if sys.argv[1] == 'train':
        sys.argv.remove(sys.argv[1])

        # --- original args (unchanged) ---
        parser.add_argument("--env", required=True, type=str)
        parser.add_argument("--logdir", default=Path("/tmp/logs"), type=Path)
        parser.add_argument("--input-norm-steps", type=int, default=100000)
        parser.add_argument("--n-itr", type=int, default=20000)
        parser.add_argument("--lr", type=float, default=1e-4)
        parser.add_argument("--eps", type=float, default=1e-5)
        parser.add_argument("--lam", type=float, default=0.95)
        parser.add_argument("--gamma", type=float, default=0.99)
        parser.add_argument("--std-dev", type=float, default=0.223)
        parser.add_argument("--learn-std", action="store_true")
        parser.add_argument("--entropy-coeff", type=float, default=0.0)
        parser.add_argument("--clip", type=float, default=0.2)
        parser.add_argument("--minibatch-size", type=int, default=64)
        parser.add_argument("--epochs", type=int, default=3)
        parser.add_argument("--use-gae", type=bool, default=True)
        parser.add_argument("--num-procs", type=int, default=12)
        parser.add_argument("--max-grad-norm", type=float, default=0.05)
        parser.add_argument("--max-traj-len", type=int, default=400)
        parser.add_argument("--no-mirror", action="store_true")
        parser.add_argument("--mirror-coeff", type=float, default=0.4)
        parser.add_argument("--eval-freq", type=int, default=100)
        parser.add_argument("--continued", type=Path, help="path to pretrained weights")
        parser.add_argument("--recurrent", action="store_true")
        parser.add_argument("--imitate", type=str, default=None)
        parser.add_argument("--imitate-coeff", type=float, default=0.3)
        parser.add_argument("--yaml", type=str, default=None)

        # --- NEW: smoothing flags (Option A) ---
        parser.add_argument("--smooth", type=str, default="none",
                            choices=["none", "hc"], help="Action smoother")
        parser.add_argument("--smooth-w", dest="smooth_w", type=int, default=32)
        parser.add_argument("--smooth-gamma", dest="smooth_gamma", type=float, default=0.18)
        parser.add_argument("--smooth-delta", dest="smooth_delta", type=float, default=0.02)
        parser.add_argument("--smooth-eta", dest="smooth_eta", type=float, default=0.6)
        parser.add_argument("--smooth-sigma2", dest="smooth_sigma2", type=float, default=1e-2)
        parser.add_argument("--smooth-cap-rho", dest="smooth_cap_rho", type=float, default=0.25)
        parser.add_argument("--smooth-cap-c", dest="smooth_cap_c", type=float, default=0.85)
        parser.add_argument("--smooth-no-adapt", dest="smooth_no_adapt", action="store_true",
                            help="Disable Wiener-like adaptive blend")
        parser.add_argument("--smooth-ema-alpha", dest="smooth_ema_alpha", type=float, default=0.9)

        args = parser.parse_args()
        run_experiment(args)

    elif sys.argv[1] == 'eval':
        sys.argv.remove(sys.argv[1])

        parser.add_argument("--path", type=Path, default=Path("/tmp/logs"))
        parser.add_argument("--out-dir", type=Path, default=None)
        parser.add_argument("--ep-len", type=int, default=10)

        # Allow eval with the same smoothing (optional)
        parser.add_argument("--smooth", type=str, default="none", choices=["none", "hc"])
        parser.add_argument("--smooth-w", dest="smooth_w", type=int, default=32)
        parser.add_argument("--smooth-gamma", dest="smooth_gamma", type=float, default=0.18)
        parser.add_argument("--smooth-delta", dest="smooth_delta", type=float, default=0.02)
        parser.add_argument("--smooth-eta", dest="smooth_eta", type=float, default=0.6)
        parser.add_argument("--smooth-sigma2", dest="smooth_sigma2", type=float, default=1e-2)
        parser.add_argument("--smooth-cap-rho", dest="smooth_cap_rho", type=float, default=0.25)
        parser.add_argument("--smooth-cap-c", dest="smooth_cap_c", type=float, default=0.85)
        parser.add_argument("--smooth-no-adapt", dest="smooth_no_adapt", action="store_true")
        parser.add_argument("--smooth-ema-alpha", dest="smooth_ema_alpha", type=float, default=0.9)

        args = parser.parse_args()

        # Load artifacts
        path_to_actor = ""
        if args.path.is_file() and args.path.suffix==".pt":
            path_to_actor = args.path
        elif args.path.is_dir():
            path_to_actor = Path(args.path, "actor.pt")
        else:
            raise Exception("Invalid path to actor module: ", args.path)

        path_to_critic = Path(path_to_actor.parent, "critic" + str(path_to_actor).split('actor')[1])
        path_to_pkl = Path(path_to_actor.parent, "experiment.pkl")

        # load experiment args (for env name & yaml)
        run_args = pickle.load(open(path_to_pkl, "rb"))

        # import the correct environment
        Env = import_env(run_args.env)
        yaml_path = Path(run_args.yaml) if ("yaml" in run_args and run_args.yaml is not None) else None

        # Build env with optional smoothing (same factory style)
        base_fn = partial(Env, path_to_yaml=yaml_path)
        _probe = base_fn()
        if not run_args.no_mirror:
            try:
                base_fn = partial(SymmetricEnv, base_fn,
                                  mirrored_obs=_probe.robot.mirrored_obs,
                                  mirrored_act=_probe.robot.mirrored_acts,
                                  clock_inds=_probe.robot.clock_inds)
            except AttributeError:
                pass
        _probe.close()

        def make_env():
            env = base_fn()
            if args.smooth == "hc":
                act_dim = int(env.action_space.shape[0])
                smoother = HCSmoother(
                    action_dim=act_dim,
                    W=args.smooth_w,
                    p=2,
                    gamma=args.smooth_gamma,
                    delta=args.smooth_delta,
                    rho=args.smooth_cap_rho,
                    cap_c=args.smooth_cap_c,
                    adaptive=(not args.smooth_no_adapt),
                    eta=args.smooth_eta,
                    sigma2=args.smooth_sigma2,
                    ema_alpha=args.smooth_ema_alpha,
                )
                env = ActionSmoothingWrapper(env, smoother)
            return env

        env = make_env()

        # Load policy
        policy = torch.load(path_to_actor, weights_only=False)
        critic = torch.load(path_to_critic, weights_only=False)
        policy.eval(); critic.eval()

        from rl.utils.eval import EvaluateEnv
        e = EvaluateEnv(env, policy, args)
        e.run()
