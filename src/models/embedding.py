import torch
from torch import nn
from transformers import BertModel

from .layers.xlstm import sLSTM, mLSTM
from .multimodal_transformer import Mul_Encoder


# from multimodal_embedding import Mul_Encoder


class MultimodalEmbedding(nn.Module):
    """
    构建word_embedding, position_embedding , modal_embedding
    """

    def __init__(self, config):
        super(MultimodalEmbedding, self).__init__()
        self.modal_size = config['modal_size']  # 模态数
        self.v_len = config['v_len']
        self.a_len = config['a_len']
        self.w_len = config['w_len']
        self.position_embedding = nn.Embedding(int(config['max_position'] / config['modal_size']),
                                               config['hidden_size'])
        self.posi_visual_embedding = nn.Embedding(config['v_len'], config['hidden_size'])
        self.posi_audio_embedding = nn.Embedding(config['a_len'], config['hidden_size'])
        self.modal_embedding = nn.Embedding(config['modal_size'], config['hidden_size'])

        self.bert = BertModel.from_pretrained(config['bert_model_path'], output_hidden_states=True)

        # 自定义
        # self.mamba = Mamba(d_model=768, d_state=16, d_conv=4, expand=2, )
        # self.qlstm = QLSTM(input_size=768, hidden_size=768, n_qubits=4, n_qlayers=2)
        self.lstm = nn.LSTM(input_size=config['visual_dim'], hidden_size=config['visual_dim'])  # 32 47

        self.esp_0 = nn.Parameter(torch.zeros(1, 1, 12))
        self.esp_0_1 = nn.Parameter(torch.zeros(1, 1, 42))
        self.esp_1 = nn.Parameter(torch.zeros(1, 12, config['visual_dim']))  # 20 35
        self.esp_2 = nn.Parameter(torch.zeros(1, 2, config['audio_dim']))  # 5  74
        self.esp_3 = nn.Parameter(torch.zeros(1, 31, 768))

        self.fc_text = nn.Linear(768, config['hidden_size'])
        self.fc_visual = nn.Linear(config['visual_dim'], config['hidden_size'])
        self.sLSTM = sLSTM(config['audio_dim'], config['hidden_size'], 2)
        self.mLSTM = mLSTM(config['visual_dim'], config['hidden_size'], 2)
        self.amLSTM = mLSTM(config['audio_dim'], config['hidden_size'], 2)

        # self.fc_visual = KANLinear(config['visual_dim'], config['word_embedding_dim'])

        # self.visual_ss2d = VSSBlock(hidden_dim=32, drop_path=0.1, attn_drop_rate=0.1, d_state=2, expand=2.0,
        #                             is_light_sr=False)

        # self.dropout_v = nn.Dropout(p=0.1)
        self.fc_audio = nn.Linear(config['audio_dim'], config['hidden_size'])
        # self.fc_audio = KANLinear(config['audio_dim'], config['word_embedding_dim'])

        # self.dropout_a = nn.Dropout(p=0.1)

        self.LayerNorm = nn.LayerNorm(config['hidden_size'], eps=config['layer_norm_eps'])
        self.dropout = nn.Dropout(config['hidden_dropout_prob'])

        self.encoder_v = Mul_Encoder(config)
        self.encoder_a = Mul_Encoder(config)

        # self.mambaformer = FinalModel(config['word_embedding_dim'], config['audio_dim'], config['visual_dim'],
        #                               config['num_head'])

        ###################################

    def forward(self, input_ids, input_mask, segment_ids, visual_embedding, audio_embedding):
        size_of_batch = input_ids.size(0)

        esp_0 = self.esp_0.repeat(size_of_batch, 69, 1)  # [128,69,12]
        esp_0_1 = self.esp_0_1.repeat(size_of_batch, 79, 1)  # [128,79,42]
        # cls_token = self.cls_token.repeat(size_of_batch, 1, 1)
        esp_1 = self.esp_1.repeat(size_of_batch, 1, 1)  # [128,12,47]
        esp_2 = self.esp_2.repeat(size_of_batch, 1, 1)  # [128,2,74]
        esp_3 = self.esp_3.repeat(size_of_batch, 1, 1)  # [128,31,768]
        """
            input_ids[48,50]
            input_mask[48,50]
            segment_ids[48,50]
            visual_embedding [48,69,20]
            audio_embedding[48,79,5/74]
        """
        visual_embedding = torch.cat([esp_0, visual_embedding], dim=2)  # [128,69,47]
        # audio_embedding = torch.cat([esp_0_1, audio_embedding], dim=2)  # 使用MOSEI数据集的时候注销掉这句话
        visual_embedding = torch.cat([esp_1, visual_embedding], dim=1)  # [48,70,32]
        audio_embedding = torch.cat([esp_2, audio_embedding], dim=1)  # [48,80,5]

        # word_embedding = torch.cat([cls_token , word_embedding] , dim= 1) #[48,50,768]
        word_embedding = \
            self.bert(input_ids=input_ids, attention_mask=input_mask, token_type_ids=segment_ids).hidden_states[12]
        word_embedding = torch.cat([esp_3, word_embedding], dim=1)
        word_embedding = self.fc_text(word_embedding)
        word_embedding = word_embedding.view(-1, 81, 256)
        # visual_embedding = self.fc_visual(visual_embedding)
        # word_embedding = self.mamba(word_embedding)

        # word_embedding, _ = self.lstm(word_embedding)

        """
            The shape of visual_embedding is [48,81,256]
        """

        # visual_embedding = self.visual_ss2d(visual_embedding, (7, 10))
        # visual_embedding, _ = self.lstm(visual_embedding)  # [48,70,32]
        # visual_embedding = visual_embedding.view(-1, 32)  # 32 47

        # visual_embedding, _ = self.mLSTM(visual_embedding)
        visual_embedding = self.fc_visual(visual_embedding)

        # visual_embedding = visual_embedding.view(-1, 81, 256)
        # visual = visual_embedding

        # audio_embedding = audio_embedding.view(-1, 74)  # 47 74
        audio_embedding = self.fc_audio(audio_embedding)
        # audio_embedding, _ = self.amLSTM(audio_embedding)
        # audio_embedding = audio_embedding.view(-1, 81, 256)

        audio = audio_embedding
        # visual position embedding
        visual_position_id = torch.arange(self.v_len, dtype=torch.long, device=visual_embedding.device).unsqueeze(0)
        visual_position_id = visual_position_id.repeat(size_of_batch, 1)
        visual_position_embedding = self.posi_visual_embedding(visual_position_id)

        # audio position embedding
        audio_position_id = torch.arange(self.a_len, dtype=torch.long, device=audio_embedding.device).unsqueeze(0)
        audio_position_id = audio_position_id.repeat(size_of_batch, 1)
        audio_position_embedding = self.posi_audio_embedding(audio_position_id)

        visual_embedding = visual_embedding + visual_position_embedding
        audio_embedding = audio_embedding + audio_position_embedding

        # visual_embedding = self.encoder_v(visual_embedding,input_mask)
        # audio_embedding = self.encoder_a(audio_embedding,input_mask)

        """
        input_embedding = torch.cat([word_embedding, visual_embedding, audio_embedding], dim=1)
        # modal_embedding
        modal_ids_0 = torch.zeros(size=(size_of_batch, self.w_len), dtype=torch.long, device=input_embedding.device)
        modal_ids_1 = torch.ones(size=(size_of_batch, self.v_len), dtype=torch.long, device=input_embedding.device)
        modal_ids_2 = 2 * torch.ones(size=(size_of_batch, self.a_len), dtype=torch.long, device=input_embedding.device)
        modal_ids = torch.cat([modal_ids_0, modal_ids_1, modal_ids_2], dim=1)
        modal_embedding = self.modal_embedding(modal_ids)

        embedding = modal_embedding + input_embedding
        embedding = self.LayerNorm(embedding)
        embedding = self.dropout(embedding)
        """

        # Process word_embedding
        modal_ids_0 = torch.zeros(size=(size_of_batch, self.w_len), dtype=torch.long, device=word_embedding.device)
        word_modal_embedding = self.modal_embedding(modal_ids_0)
        word_embedding = self.LayerNorm(word_modal_embedding + word_embedding)
        word_embedding = self.dropout(word_embedding)
        #
        # # Process visual_embedding
        # modal_ids_1 = torch.ones(size=(size_of_batch, self.v_len), dtype=torch.long, device=visual_embedding.device)
        # visual_modal_embedding = self.modal_embedding(modal_ids_1)
        # visual_embedding = self.LayerNorm(visual_modal_embedding + visual_embedding)
        # visual_embedding = self.dropout(visual_embedding)
        #
        # # Process audio_embedding
        # modal_ids_2 = 2 * torch.ones(size=(size_of_batch, self.a_len), dtype=torch.long, device=audio_embedding.device)
        # audio_modal_embedding = self.modal_embedding(modal_ids_2)
        # audio_embedding = self.LayerNorm(audio_modal_embedding + audio_embedding)
        # audio_embedding = self.dropout(audio_embedding)

        # Optionally, further process or use each embedding separately

        # print(visual_position_embedding)
        # return word_embedding, visual_embedding, audio_embedding
        return word_embedding, visual_embedding, audio_embedding
        # return word_embedding, visual, audio
