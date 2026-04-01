import torch

from .Encoder_MP_Decoder import *
from .Discriminator import Discriminator
from .Decoder import Decoder

class Network:

	def __init__(self, H, W, message_length, noise_layers, device, batch_size, lr, with_diffusion=False):
		# device
		self.device = device

		# network
		if not with_diffusion:
			self.encoder_decoder = EncoderDecoder(H, W, message_length, noise_layers).to(device)
		else:
			self.encoder_decoder = EncoderDecoder_Diffusion(H, W, message_length, noise_layers).to(device)

		self.discriminator = Discriminator().to(device)
		self.dual_decoder = Decoder(H, W, message_length).to(device)

		# mark "cover" as 1, "encoded" as 0
		self.label_cover = torch.full((batch_size, 1), 1, dtype=torch.float, device=device)
		self.label_encoded = torch.full((batch_size, 1), 0, dtype=torch.float, device=device)

		# optimizer
		print(lr)
		self.opt_encoder_decoder = torch.optim.Adam(self.encoder_decoder.parameters(), lr=lr)
		self.opt_discriminator = torch.optim.Adam(self.discriminator.parameters(), lr=lr)
		self.opt_dual_decoder = torch.optim.Adam(self.dual_decoder.parameters(), lr=lr)

		# loss function
		self.criterion_BCE = nn.BCEWithLogitsLoss().to(device)
		self.criterion_MSE = nn.MSELoss().to(device)

		# weight of encoder-decoder loss
		self.discriminator_weight = 0.0001
		self.encoder_weight = 1
		self.decoder_weight = 10

	def train(self, images: torch.Tensor, messages: torch.Tensor):
		self.encoder_decoder.train()
		self.discriminator.train()

		with torch.enable_grad():
			# use device to compute
			images, messages = images.to(self.device), messages.to(self.device)
			encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)

			'''
			train discriminator
			'''
			self.opt_discriminator.zero_grad()

			# RAW : target label for image should be "cover"(1)
			d_label_cover = self.discriminator(images)
			d_cover_loss = self.criterion_BCE(d_label_cover, self.label_cover[:d_label_cover.shape[0]])
			d_cover_loss.backward()

			# GAN : target label for encoded image should be "encoded"(0)
			d_label_encoded = self.discriminator(encoded_images.detach())
			d_encoded_loss = self.criterion_BCE(d_label_encoded, self.label_encoded[:d_label_encoded.shape[0]])
			d_encoded_loss.backward()

			self.opt_discriminator.step()

			'''
			train encoder and decoder
			'''
			self.opt_encoder_decoder.zero_grad()

			# GAN : target label for encoded image should be "cover"(0)
			g_label_decoded = self.discriminator(encoded_images)
			g_loss_on_discriminator = self.criterion_BCE(g_label_decoded, self.label_cover[:g_label_decoded.shape[0]])

			# RAW : the encoded image should be similar to cover image
			g_loss_on_encoder = self.criterion_MSE(encoded_images, images)

			# RESULT : the decoded message should be similar to the raw message
			g_loss_on_decoder = self.criterion_MSE(decoded_messages, messages)

			# full loss
			g_loss = self.discriminator_weight * g_loss_on_discriminator + self.encoder_weight * g_loss_on_encoder + \
					 self.decoder_weight * g_loss_on_decoder

			g_loss.backward()
			self.opt_encoder_decoder.step()

			# psnr
			psnr = kornia.losses.psnr_loss(encoded_images.detach(), images, 2)

			# ssim
			ssim = 1 - 2 * kornia.losses.ssim_loss(encoded_images.detach(), images, window_size=5, reduction="mean")

		'''
		decoded message error rate
		'''
		error_rate = self.decoded_message_error_rate_batch(messages, decoded_messages)

		result = {
			"error_rate": error_rate,
			"psnr": psnr,
			"ssim": ssim,
			"g_loss": g_loss,
			"g_loss_on_discriminator": g_loss_on_discriminator,
			"g_loss_on_encoder": g_loss_on_encoder,
			"g_loss_on_decoder": g_loss_on_decoder,
			"d_cover_loss": d_cover_loss,
			"d_encoded_loss": d_encoded_loss
		}
		return result

	def train_dual_decoder(self, images: torch.Tensor, messages: torch.Tensor, perturbations: torch.Tensor):
		self.encoder_decoder.train()
		self.dual_decoder.train()
		self.opt_dual_decoder.zero_grad()
		with torch.no_grad():
			encoded_images = self.encoder_decoder.encoder(images, messages)
			encoded_images_w = encoded_images + perturbations
			noised_images_w = self.encoder_decoder.noise([encoded_images_w, images + perturbations])
			clean_messages_w = self.dual_decoder(encoded_images_w)

		with torch.enable_grad():
			noised_messages_w = self.dual_decoder(noised_images_w)

			# RESULT : the decoded message should be similar to the raw message
			g_loss = self.criterion_MSE(noised_messages_w, messages)

			g_loss.backward()
			self.opt_dual_decoder.step()
		'''
		decoded message error rate
		'''
		clean_error_rate = self.decoded_message_error_rate_batch(messages, clean_messages_w)
		noised_error_rate = self.decoded_message_error_rate_batch(messages, noised_messages_w)

		psnr = kornia.losses.psnr_loss(encoded_images_w.detach(), images, 2)
		ssim = 1 - 2 * kornia.losses.ssim_loss(encoded_images_w.detach(), images, window_size=5, reduction="mean")
		result = {
			"clean_error_rate": clean_error_rate,
			"noised_error_rate": noised_error_rate,
			"psnr": psnr,
			"ssim": ssim
		}
		return result

	def validation(self, images: torch.Tensor, messages: torch.Tensor, perturbations: torch.Tensor):
		self.encoder_decoder.eval()
		self.dual_decoder.eval()
		self.discriminator.eval()

		with torch.no_grad():
			# use device to compute
			images, messages = images.to(self.device), messages.to(self.device)
			encoded_images, noised_images, decoded_messages = self.encoder_decoder(images, messages)

			encoded_images = self.encoder_decoder.encoder(images, messages)
			noised_images = self.encoder_decoder.noise([encoded_images, images])
			clean_messages = self.encoder_decoder.decoder(encoded_images)
			noised_messages = self.encoder_decoder.decoder(noised_images)

			encoded_images_w = encoded_images + perturbations
			noised_images_w = self.encoder_decoder.noise([encoded_images_w, images + perturbations])
			clean_messages_w = self.dual_decoder(encoded_images_w)
			noised_messages_w = self.dual_decoder(noised_images_w)

			psnr = kornia.losses.psnr_loss(encoded_images.detach(), images, 2)
			ssim = 1 - 2 * kornia.losses.ssim_loss(encoded_images.detach(), images, window_size=5, reduction="mean")
			psnr_w = kornia.losses.psnr_loss(encoded_images_w.detach(), images, 2)
			ssim_w = 1 - 2 * kornia.losses.ssim_loss(encoded_images.detach(), images, window_size=5, reduction="mean")

		'''
		decoded message error rate
		'''
		clean_error_rate = self.decoded_message_error_rate_batch(messages, clean_messages)
		jpeg_error_rate = self.decoded_message_error_rate_batch(messages, noised_messages)
		clean_error_rate_w = self.decoded_message_error_rate_batch(messages, clean_messages_w)
		jpeg_error_rate_w = self.decoded_message_error_rate_batch(messages, noised_messages_w)

		result = {
			"clean_error_rate": clean_error_rate,
			"jpeg_error_rate": jpeg_error_rate,
			"clean_error_rate_w": clean_error_rate_w,
			"jpeg_error_rate_w": jpeg_error_rate_w,
			"psnr": psnr,
			"ssim": ssim,
			"psnr_w": psnr_w,
			"ssim_w": ssim_w,
		}

		return result, (images, encoded_images, noised_images, messages, decoded_messages)

	def decoded_message_error_rate(self, message, decoded_message):
		length = message.shape[0]

		message = message.gt(0.5)
		decoded_message = decoded_message.gt(0.5)
		error_rate = float(sum(message != decoded_message)) / length
		return error_rate

	def decoded_message_error_rate_batch(self, messages, decoded_messages):
		error_rate = 0.0
		batch_size = len(messages)
		for i in range(batch_size):
			error_rate += self.decoded_message_error_rate(messages[i], decoded_messages[i])
		error_rate /= batch_size
		return error_rate

	def save_model(self, path_encoder_decoder: str, path_discriminator: str):
		torch.save(self.encoder_decoder.state_dict(), path_encoder_decoder)
		torch.save(self.discriminator.state_dict(), path_discriminator)

	def load_model(self, path_encoder_decoder: str, path_discriminator: str):
		# self.load_model_ed(path_encoder_decoder)
		self.load_encoder_decoder(path_encoder_decoder)
		self.load_model_dis(path_discriminator)

	def load_model_ed(self, path_encoder_decoder: str):
		self.encoder_decoder.load_state_dict(torch.load(path_encoder_decoder))

	def load_encoder_decoder(self, path_encoder_decoder: str):
		pretrained_dict = torch.load(path_encoder_decoder)
		model_dict = self.encoder_decoder.state_dict()
		pretrained_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict}
		model_dict.update(pretrained_dict)
		self.encoder_decoder.load_state_dict(model_dict)

	def load_dual_decoder(self, path: str, transfer=True):
		if transfer:
			pretrained_dict = torch.load(path)
			model_dict = self.dual_decoder.state_dict()
			pretrained_dict = {'.'.join(k.split('.')[1:]): v for k, v in pretrained_dict.items() if k.split('.')[0] == 'decoder'}
			model_dict.update(pretrained_dict)
			self.dual_decoder.load_state_dict(model_dict)
		else:
			self.dual_decoder.load_state_dict(torch.load(path))


	def load_model_dis(self, path_discriminator: str):
		self.discriminator.load_state_dict(torch.load(path_discriminator))
