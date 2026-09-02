import copy
from components.episode_buffer import EpisodeBatch
from learners.q_learner import QLearner
from modules.mixers.causal_qmix import CausalQMixer
import torch as th
from torch.optim import Adam


class CausalQLearner(QLearner):
    """
    QLearner modified for Causal-QMIX.
    """

    def __init__(self, mac, scheme, logger, args):
        super().__init__(mac, scheme, logger, args)

        if getattr(args, 'causal_mixer', False):
            self.mixer = CausalQMixer(args)
            self.target_mixer = copy.deepcopy(self.mixer)

            self.params = list(mac.parameters()) + list(self.mixer.parameters())

            self.optimiser = Adam(
                self.params,
                lr=args.lr
            )

            self.logger.console_logger.info(
                "Using Causal-QMIX mixer"
            )

    def train(self, batch: EpisodeBatch, t_env: int, episode_num: int):

        # ============================================================
        # GET DATA FROM BATCH
        # ============================================================

        rewards = batch["reward"][:, :-1]
        actions = batch["actions"][:, :-1]
        terminated = batch["terminated"][:, :-1]
        mask = batch["filled"][:, :-1].float()

        # Do not train on transitions after an episode terminates
        mask[:, 1:] = mask[:, 1:] * (1 - terminated[:, :-1])

        avail_actions = batch["avail_actions"]

        # ============================================================
        # CURRENT AGENT Q-VALUES
        # ============================================================

        mac_out = []

        self.mac.init_hidden(batch.batch_size)

        for t in range(batch.max_seq_length):
            agent_outs = self.mac.forward(batch, t=t)
            mac_out.append(agent_outs)

        mac_out = th.stack(mac_out, dim=1)

        # Mask unavailable actions
        mac_out[avail_actions == 0] = -9999999

        # Select Q-value corresponding to the action actually taken
        chosen_action_qvals = th.gather(
            mac_out[:, :-1],
            dim=3,
            index=actions
        ).squeeze(3)

        # Shape:
        # [batch, time, n_agents]

        # ============================================================
        # TARGET AGENT Q-VALUES
        # ============================================================

        target_mac_out = []

        self.target_mac.init_hidden(batch.batch_size)

        for t in range(batch.max_seq_length):
            target_agent_outs = self.target_mac.forward(batch, t=t)
            target_mac_out.append(target_agent_outs)

        target_mac_out = th.stack(
            target_mac_out[1:],
            dim=1
        )

        # Mask unavailable actions
        target_mac_out[avail_actions[:, 1:] == 0] = -9999999

        # ============================================================
        # DOUBLE Q-LEARNING
        # ============================================================

        mac_out_detach = mac_out.clone().detach()

        mac_out_detach[avail_actions == 0] = -9999999

        cur_max_actions = mac_out_detach[:, 1:].max(
            dim=3,
            keepdim=True
        )[1]

        target_max_qvals = th.gather(
            target_mac_out,
            3,
            cur_max_actions
        ).squeeze(3)

        # ============================================================
        # DIMENSIONS
        # ============================================================

        B = batch.batch_size
        T = batch.max_seq_length - 1
        n = self.args.n_agents
        sd = self.args.state_shape

        states = batch["state"][:, :-1]
        next_states = batch["state"][:, 1:]

        # ============================================================
        # CAUSAL-QMIX MIXING
        # ============================================================

        if self.args.causal_mixer:

            # One-hot actions:
            # [B, T, n_agents, n_actions]
            actions_onehot = batch["actions_onehot"][:, :-1]

            # Flatten batch and time
            chosen_flat = chosen_action_qvals.reshape(
                B * T,
                n
            )

            states_flat = states.reshape(
                B * T,
                sd
            )

            actions_flat = actions_onehot.reshape(
                B * T,
                n,
                self.args.n_actions
            )

            # --------------------------------------------------------
            # CAUSAL MIXER
            # --------------------------------------------------------

            q_tot_flat, causal_weights = self.mixer(
                chosen_flat,
                states_flat,
                actions_flat
            )

            q_tot = q_tot_flat.reshape(
                B,
                T,
                1
            )

            # --------------------------------------------------------
            # TARGET MIXER
            # --------------------------------------------------------

            target_flat = target_max_qvals.reshape(
                B * T,
                n
            )

            nstates_flat = next_states.reshape(
                B * T,
                sd
            )

            target_q_tot_flat, _ = self.target_mixer(
                target_flat,
                nstates_flat,
                None
            )

            target_q_tot = target_q_tot_flat.reshape(
                B,
                T,
                1
            )

            # --------------------------------------------------------
            # CAUSAL AUXILIARY LOSS
            # --------------------------------------------------------

            rewards_flat = rewards.reshape(
                B * T
            )

            causal_loss, _ = self.mixer.get_causal_loss(
                states_flat,
                actions_flat,
                rewards_flat
            )

        else:

            # ========================================================
            # STANDARD MIXING FALLBACK
            # ========================================================

            chosen_flat = chosen_action_qvals.reshape(
                B * T,
                n
            )

            states_flat = states.reshape(
                B * T,
                sd
            )

            q_tot_flat, _ = self.mixer(
                chosen_flat,
                states_flat,
                None
            )

            q_tot = q_tot_flat.reshape(
                B,
                T,
                1
            )

            target_flat = target_max_qvals.reshape(
                B * T,
                n
            )

            nstates_flat = next_states.reshape(
                B * T,
                sd
            )

            target_q_tot_flat, _ = self.target_mixer(
                target_flat,
                nstates_flat,
                None
            )

            target_q_tot = target_q_tot_flat.reshape(
                B,
                T,
                1
            )

            causal_loss = 0

        # ============================================================
        # TD TARGET
        # ============================================================

        targets = (
            rewards
            + self.args.gamma
            * (1 - terminated)
            * target_q_tot.detach()
        )

        # ============================================================
        # TD ERROR
        # ============================================================

        td_error = q_tot - targets.detach()

        masked_td_error = td_error * mask

        td_loss = (
            (masked_td_error ** 2).sum()
            / mask.sum()
        )

        # ============================================================
        # TOTAL LOSS
        # ============================================================

        if self.args.causal_mixer:
            loss = (
                td_loss
                + self.args.causal_weight * causal_loss
            )
        else:
            loss = td_loss

        # ============================================================
        # OPTIMIZATION
        # ============================================================

        self.optimiser.zero_grad()

        loss.backward()

        grad_norm = th.nn.utils.clip_grad_norm_(
            self.params,
            self.args.grad_norm_clip
        )

        self.optimiser.step()

        # ============================================================
        # UPDATE TARGET NETWORKS
        # ============================================================

        if (
            episode_num - self.last_target_update_episode
        ) / self.args.target_update_interval >= 1.0:

            self._update_targets()

            self.last_target_update_episode = episode_num

        # ============================================================
        # LOGGING
        # ============================================================

        if t_env - self.log_stats_t >= self.args.learner_log_interval:

            mask_elems = mask.sum().item()

            # --------------------------------------------------------
            # Standard QMIX statistics
            # --------------------------------------------------------

            self.logger.log_stat(
                "loss",
                loss.item(),
                t_env
            )

            self.logger.log_stat(
                "td_loss",
                td_loss.item(),
                t_env
            )

            self.logger.log_stat(
                "grad_norm",
                grad_norm.item(),
                t_env
            )

            self.logger.log_stat(
                "td_error_abs",
                masked_td_error.abs().sum().item()
                / mask_elems,
                t_env
            )

            self.logger.log_stat(
                "q_taken_mean",
                (chosen_action_qvals * mask).sum().item()
                / (mask_elems * n),
                t_env
            )

            self.logger.log_stat(
                "target_mean",
                (targets * mask).sum().item()
                / (mask_elems * n),
                t_env
            )

            # --------------------------------------------------------
            # CAUSAL-QMIX statistics
            # --------------------------------------------------------

            if self.args.causal_mixer:

                self.logger.log_stat(
                    "causal_loss",
                    causal_loss.item(),
                    t_env
                )

                # Overall causal weight statistics
                self.logger.log_stat(
                    "causal_weights_mean",
                    causal_weights.mean().item(),
                    t_env
                )

                self.logger.log_stat(
                    "causal_weights_std",
                    causal_weights.std().item(),
                    t_env
                )

                # ----------------------------------------------------
                # Individual agent causal weights
                # ----------------------------------------------------

                for agent_idx in range(n):

                    agent_weight = causal_weights[:, agent_idx]

                    self.logger.log_stat(
                        f"causal_weight_agent_{agent_idx + 1}",
                        agent_weight.mean().item(),
                        t_env
                    )

            self.log_stats_t = t_env