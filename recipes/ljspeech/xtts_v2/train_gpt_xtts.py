import os
import torch
from coqpit import Coqpit

from trainer import Trainer, TrainerArgs

from TTS.config.shared_configs import BaseDatasetConfig
from TTS.tts.datasets import load_tts_samples
from TTS.tts.layers.xtts.trainer.gpt_trainer import GPTArgs, GPTTrainer, GPTTrainerConfig, XttsAudioConfig
from TTS.tts.models.xtts import Xtts
from TTS.utils.manage import ModelManager

# Logging parameters
RUN_NAME = "GPT_XTTS_v2.0_LJSpeech_FT_Distillation"
PROJECT_NAME = "XTTS_trainer"
DASHBOARD_LOGGER = "tensorboard"
LOGGER_URI = None

# Set here the path that the checkpoints will be saved. Default: ./run/training/
OUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run", "training")

# Training Parameters
OPTIMIZER_WD_ONLY_ON_WEIGHTS = True  # for multi-gpu training please make it False
START_WITH_EVAL = True  # if True it will star with evaluation
BATCH_SIZE = 3  # set here the batch size
GRAD_ACUMM_STEPS = 84  # set here the grad accumulation steps
# Note: we recommend that BATCH_SIZE * GRAD_ACUMM_STEPS need to be at least 252 for more efficient training. You can increase/decrease BATCH_SIZE but then set GRAD_ACUMM_STEPS accordingly.

# Distillation Parameters
DISTILLATION_ENABLED = True
TEACHER_MODEL_PATH = "./run/training//XTTS_v2.0_original_model_files/best_model.pth"  # Path to the teacher model (larger, better performing)
DISTILLATION_TEMPERATURE = 4.0  # Temperature for distillation (higher = softer probabilities)
DISTILLATION_ALPHA = 0.7  # Weight for distillation loss vs original loss (0.7 = 70% distillation, 30% original)
DISTILLATION_LOSS_WEIGHT = 1.0  # Overall weight for distillation loss

# Define here the dataset that you want to use for the fine-tuning on.
config_dataset = BaseDatasetConfig(
    formatter="ljspeech",
    dataset_name="ljspeech",
    path="/home/afraij/Documents/TTS_fork/TTS/recipes/ljspeech/LJSpeech-1.1/",
    meta_file_train="/home/afraij/Documents/TTS_fork/TTS/recipes/ljspeech/LJSpeech-1.1/metadata.csv",
    language="en",
)

# Add here the configs of the datasets
DATASETS_CONFIG_LIST = [config_dataset]

# Define the path where XTTS v2.0.1 files will be downloaded
CHECKPOINTS_OUT_PATH = os.path.join(OUT_PATH, "XTTS_v2.0_original_model_files/")
os.makedirs(CHECKPOINTS_OUT_PATH, exist_ok=True)


# DVAE files
DVAE_CHECKPOINT_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/dvae.pth"
MEL_NORM_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/mel_stats.pth"

# Set the path to the downloaded files
DVAE_CHECKPOINT = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(DVAE_CHECKPOINT_LINK))
MEL_NORM_FILE = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(MEL_NORM_LINK))

# download DVAE files if needed
if not os.path.isfile(DVAE_CHECKPOINT) or not os.path.isfile(MEL_NORM_FILE):
    print(" > Downloading DVAE files!")
    ModelManager._download_model_files([MEL_NORM_LINK, DVAE_CHECKPOINT_LINK], CHECKPOINTS_OUT_PATH, progress_bar=True)


# Download XTTS v2.0 checkpoint if needed
TOKENIZER_FILE_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/vocab.json"
XTTS_CHECKPOINT_LINK = "https://coqui.gateway.scarf.sh/hf-coqui/XTTS-v2/main/model.pth"

# XTTS transfer learning parameters: You we need to provide the paths of XTTS model checkpoint that you want to do the fine tuning.
TOKENIZER_FILE = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(TOKENIZER_FILE_LINK))  # vocab.json file
XTTS_CHECKPOINT = os.path.join(CHECKPOINTS_OUT_PATH, os.path.basename(XTTS_CHECKPOINT_LINK))  # model.pth file

# download XTTS v2.0 files if needed
if not os.path.isfile(TOKENIZER_FILE) or not os.path.isfile(XTTS_CHECKPOINT):
    print(" > Downloading XTTS v2.0 files!")
    ModelManager._download_model_files(
        [TOKENIZER_FILE_LINK, XTTS_CHECKPOINT_LINK], CHECKPOINTS_OUT_PATH, progress_bar=True
    )


# Training sentences generations
SPEAKER_REFERENCE = [
    "./tests/data/ljspeech/wavs/LJ001-0002.wav"  # speaker reference to be used in training test sentences
]
LANGUAGE = config_dataset.language


class DistillationGPTTrainer(GPTTrainer):
    """GPT Trainer with distillation support"""
    
    def __init__(self, config: Coqpit):
        super().__init__(config)
        
        # Initialize teacher model for distillation
        if DISTILLATION_ENABLED and os.path.exists(TEACHER_MODEL_PATH):
            print(f" > Loading teacher model from: {TEACHER_MODEL_PATH}")
            self.teacher_model = Xtts(self.config)
            self.teacher_model.tokenizer = self.xtts.tokenizer
            self.teacher_model.init_models()
            
            # Load teacher model weights
            teacher_checkpoint = torch.load(TEACHER_MODEL_PATH, map_location=torch.device("cpu"))
            if "model" in teacher_checkpoint:
                teacher_checkpoint = teacher_checkpoint["model"]
            
            # Load teacher model state dict
            self.teacher_model.load_state_dict(teacher_checkpoint, strict=False)
            self.teacher_model.eval()  # Set teacher to evaluation mode
            print(" > Teacher model loaded successfully!")
        else:
            self.teacher_model = None
            if DISTILLATION_ENABLED:
                print(f" > Warning: Teacher model not found at {TEACHER_MODEL_PATH}. Distillation disabled.")
    
    @classmethod
    def init_from_config(cls, config: Coqpit):
        """Initialize the model from config"""
        return cls(config)
    
    def compute_distillation_loss(self, student_logits, teacher_logits, temperature=DISTILLATION_TEMPERATURE):
        """Compute KL divergence loss for distillation"""
        import torch.nn.functional as F
        
        # Apply temperature scaling
        student_logits_scaled = student_logits / temperature
        teacher_logits_scaled = teacher_logits / temperature
        
        # Compute softmax probabilities
        student_probs = F.softmax(student_logits_scaled, dim=-1)
        teacher_probs = F.softmax(teacher_logits_scaled, dim=-1)
        
        # Compute KL divergence loss
        distillation_loss = F.kl_div(
            student_probs.log(), 
            teacher_probs, 
            reduction='batchmean'
        ) * (temperature ** 2)  # Scale back the loss
        
        return distillation_loss
    
    def forward_with_logits(self, text_inputs, text_lengths, audio_codes, wav_lengths, cond_mels, cond_idxs, cond_lens):
        """Forward pass that returns logits for distillation"""
        # Get logits from the GPT model
        text_emb = self.xtts.gpt.text_embedding(text_inputs) + self.xtts.gpt.text_pos_embedding(text_inputs)
        mel_emb = self.xtts.gpt.mel_embedding(audio_codes) + self.xtts.gpt.mel_pos_embedding(audio_codes)
        
        # Compute speech conditioning input
        cond_latents = self.xtts.gpt.get_style_emb(cond_mels).transpose(1, 2)
        
        # Get logits
        text_logits, mel_logits = self.xtts.gpt.get_logits(
            text_emb,
            self.xtts.gpt.text_head,
            mel_emb,
            self.xtts.gpt.mel_head,
            prompt=cond_latents,
            get_attns=False,
            return_latent=False,
        )
        
        return text_logits, mel_logits
    
    def train_step(self, batch, criterion):
        loss_dict = {}
        cond_mels = batch["cond_mels"]
        text_inputs = batch["text_inputs"]
        text_lengths = batch["text_lengths"]
        audio_codes = batch["audio_codes"]
        wav_lengths = batch["wav_lengths"]
        cond_idxs = batch["cond_idxs"]
        cond_lens = batch["cond_lens"]

        # Student model forward pass (original training)
        loss_text, loss_mel, _ = self.forward(
            text_inputs, text_lengths, audio_codes, wav_lengths, cond_mels, cond_idxs, cond_lens
        )
        
        # Original losses
        loss_dict["loss_text_ce"] = loss_text * self.args.gpt_loss_text_ce_weight
        loss_dict["loss_mel_ce"] = loss_mel * self.args.gpt_loss_mel_ce_weight
        original_loss = loss_dict["loss_text_ce"] + loss_dict["loss_mel_ce"]
        
        # Distillation loss
        distillation_loss = 0.0
        if DISTILLATION_ENABLED and self.teacher_model is not None:
            # Get student logits
            student_text_logits, student_mel_logits = self.forward_with_logits(
                text_inputs, text_lengths, audio_codes, wav_lengths, cond_mels, cond_idxs, cond_lens
            )
            
            with torch.no_grad():
                # Get teacher logits
                teacher_text_logits, teacher_mel_logits = self.teacher_model.gpt.get_logits(
                    self.teacher_model.gpt.text_embedding(text_inputs) + self.teacher_model.gpt.text_pos_embedding(text_inputs),
                    self.teacher_model.gpt.text_head,
                    self.teacher_model.gpt.mel_embedding(audio_codes) + self.teacher_model.gpt.mel_pos_embedding(audio_codes),
                    self.teacher_model.gpt.mel_head,
                    prompt=self.teacher_model.gpt.get_style_emb(cond_mels).transpose(1, 2),
                    get_attns=False,
                    return_latent=False,
                )
            
            # Compute distillation loss for text and mel logits
            text_distillation_loss = self.compute_distillation_loss(
                student_text_logits, 
                teacher_text_logits
            )
            mel_distillation_loss = self.compute_distillation_loss(
                student_mel_logits, 
                teacher_mel_logits
            )
            distillation_loss = text_distillation_loss + mel_distillation_loss
            
            loss_dict["distillation_loss"] = distillation_loss * DISTILLATION_LOSS_WEIGHT
            
            # Combined loss: alpha * distillation + (1-alpha) * original
            total_loss = (DISTILLATION_ALPHA * distillation_loss + 
                         (1 - DISTILLATION_ALPHA) * original_loss)
        else:
            total_loss = original_loss
        
        loss_dict["loss"] = total_loss
        return {"model_outputs": None}, loss_dict


def main():
    # init args and config
    model_args = GPTArgs(
        max_conditioning_length=132300,  # 6 secs
        min_conditioning_length=66150,  # 3 secs
        debug_loading_failures=False,
        max_wav_length=255995,  # ~11.6 seconds
        max_text_length=200,
        mel_norm_file=MEL_NORM_FILE,
        dvae_checkpoint=DVAE_CHECKPOINT,
        xtts_checkpoint=XTTS_CHECKPOINT,  # checkpoint path of the model that you want to fine-tune
        tokenizer_file=TOKENIZER_FILE,
        gpt_num_audio_tokens=1026,
        gpt_start_audio_token=1024,
        gpt_stop_audio_token=1025,
        gpt_use_masking_gt_prompt_approach=True,
        gpt_use_perceiver_resampler=True,
    )
    # define audio config
    audio_config = XttsAudioConfig(sample_rate=22050, dvae_sample_rate=22050, output_sample_rate=24000)
    # training parameters config
    config = GPTTrainerConfig(
        output_path=OUT_PATH,
        model_args=model_args,
        run_name=RUN_NAME,
        project_name=PROJECT_NAME,
        run_description="""
            GPT XTTS training with distillation
            """,
        dashboard_logger=DASHBOARD_LOGGER,
        logger_uri=LOGGER_URI,
        audio=audio_config,
        batch_size=BATCH_SIZE,
        batch_group_size=48,
        eval_batch_size=BATCH_SIZE,
        num_loader_workers=8,
        eval_split_max_size=256,
        print_step=50,
        plot_step=100,
        log_model_step=1000,
        save_step=10000,
        save_n_checkpoints=1,
        save_checkpoints=True,
        # target_loss="loss",
        print_eval=False,
        # Optimizer values like tortoise, pytorch implementation with modifications to not apply WD to non-weight parameters.
        optimizer="AdamW",
        optimizer_wd_only_on_weights=OPTIMIZER_WD_ONLY_ON_WEIGHTS,
        optimizer_params={"betas": [0.9, 0.96], "eps": 1e-8, "weight_decay": 1e-2},
        lr=5e-06,  # learning rate
        lr_scheduler="MultiStepLR",
        # it was adjusted accordly for the new step scheme
        lr_scheduler_params={"milestones": [50000 * 18, 150000 * 18, 300000 * 18], "gamma": 0.5, "last_epoch": -1},
        test_sentences=[
            {
                "text": "It took me quite a long time to develop a voice, and now that I have it I'm not going to be silent.",
                "speaker_wav": SPEAKER_REFERENCE,
                "language": LANGUAGE,
            },
            {
                "text": "This cake is great. It's so delicious and moist.",
                "speaker_wav": SPEAKER_REFERENCE,
                "language": LANGUAGE,
            },
        ],
    )

    # init the model from config (use distillation trainer)
    model = DistillationGPTTrainer.init_from_config(config)

    # load training samples
    train_samples, eval_samples = load_tts_samples(
        DATASETS_CONFIG_LIST,
        eval_split=True,
        eval_split_max_size=config.eval_split_max_size,
        eval_split_size=config.eval_split_size,
    )

    # init the trainer and 🚀
    trainer = Trainer(
        TrainerArgs(
            restore_path=None,  # xtts checkpoint is restored via xtts_checkpoint key so no need of restore it using Trainer restore_path parameter
            skip_train_epoch=False,
            start_with_eval=START_WITH_EVAL,
            grad_accum_steps=GRAD_ACUMM_STEPS,
        ),
        config,
        output_path=OUT_PATH,
        model=model,
        train_samples=train_samples,
        eval_samples=eval_samples,
    )
    trainer.fit()


if __name__ == "__main__":
    main()
