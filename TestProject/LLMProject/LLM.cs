using AI_Library.Data.Datasets;
using AI_Library.Data.NLP;
using AI_Library.Machine_Learning.Neural_Networks.Engine;
using AI_Library.Machine_Learning.Neural_Networks.Layers;
using AI_Library.Machine_Learning.Neural_Networks.RecurrentNeuralNetworks;
using AI_Library.Optim;
using AI_Library.Utils;

namespace TestProject.LLMProject
{
	public class LLMModel : RNNModel
	{
		private EmbeddingLayer embedding_layer;
		private GRU gru_layer_1;
		private GRU gru_layer_2;
		private Dropout dropout_layer_1;
		private Dropout dropout_layer_2;
		private LayerNorm norm_layer;
		private LinearLayer linear_output;
		public LLMModel(int input_size, int hidden_size, int output)
		{
			embedding_layer = new EmbeddingLayer(hidden_size, input_size);
			gru_layer_1 = new GRU(hidden_size, hidden_size);
			gru_layer_2 = new GRU(hidden_size, hidden_size);
			dropout_layer_1 = new Dropout(0.3);
			dropout_layer_2 = new Dropout(0.3);
			norm_layer = new LayerNorm(hidden_size);
			linear_output = new LinearLayer(hidden_size, output);
			param_layers = [embedding_layer, gru_layer_1, gru_layer_2, norm_layer, linear_output];
		}
		public override (List<Value>, List<List<Value>>) Forward(List<Value> x, List<List<Value>> hidden_state)
		{
			List<List<Value>> hiddens = new List<List<Value>>();
			List<Value> output = embedding_layer.Forward(x);
			output = gru_layer_1.Forward(output, hidden_state[0]);
			hiddens.Add([.. output]);
			output = dropout_layer_1.Forward(output);
			output = gru_layer_2.Forward(output, hidden_state[1]);
			hiddens.Add([.. output]);
			output = norm_layer.Forward(dropout_layer_2.Forward(output));
			return (linear_output.Forward(output), hiddens);
		}
	}
	public class LLM
	{
		private NLPDataset dataset;
		private Vocab vocab;
		public RNNModel model;

		private readonly double NOISE_VAL = 0;
		private const double CORRECT_VAL = 0.95;
		private const int HIDDEN_SIZE = 32;
		private const int NETWORK_DEPTH = 2;
		private const int MAX_LENGTH = 16;
		public LLM(string folder_path) 
		{
			dataset = new NLPDataset(folder_path);
			vocab = dataset.vocab;
			NOISE_VAL = 1 / vocab.vocab_size;
			model = new LLMModel(vocab.vocab_size, HIDDEN_SIZE, vocab.vocab_size);
		}
		public void DatasetTest()
		{
			Console.WriteLine(dataset.Count);
			foreach (var item in dataset[6])
			{
				Console.Write(vocab.itos[(int)(item.data)]);
				Console.Write(" ");
			}
			Console.WriteLine();
		}
		public void Train(int epochs = 1, int max_sentences = 1000, bool safe = true, int print_every = 100, bool random = true)
		{
			model.Train();
			int sentence_count = 0;
			Adam optimizer = new Adam(model.Parameters(), 0.005);
			Console.WriteLine($"Vocab Size: {vocab.vocab_size}");
			Console.WriteLine($"Model Param count: {model.Parameters().Count}");
			Console.WriteLine($"Dataset length: {dataset.Count}");
			for (int epoch = 0; epoch < epochs; epoch++) 
			{
				if(print_every > 0) Console.WriteLine($"Starting Epoch {epoch + 1}");
				int word_count = 0;
				double loss_sum = 0.0;
				for (int sentence_idx = 0; sentence_idx < dataset.Len; sentence_idx++) 
				{
					sentence_count++;
					List<Value> sentence = dataset[sentence_idx];
					if(random) sentence = dataset[RandomGen.rand.Next(sentence_count)];
					List<List<Value>> hiddens = Functional.ConstantMatrix(0, HIDDEN_SIZE, NETWORK_DEPTH);
					List<Value> model_inputs = [sentence[0]];
					Value loss = 0.0;
					for(int word_idx = 0; word_idx < sentence.Count-1; word_idx++)
					{
						word_count++;
						Value correct_word = sentence[word_idx];
						List<Value> target = makeTarget(correct_word);
						(List<Value> model_probs, List<List<Value>> new_hiddens) = model.Forward(model_inputs, hiddens);
						hiddens = new_hiddens;
						model_probs = Functional.SoftMax(model_probs);
						loss += Functional.CrossEntropyLoss(model_probs, target);
						Value out_idx = Functional.multinomial(model_probs);
						if(safe) model_inputs = [out_idx];
						else model_inputs = [out_idx];
					}
					loss_sum += loss.data;
					optimizer.zero_grad();
					loss.Backward();
					optimizer.step();
					if ((sentence_idx + 1) % print_every == 0 && print_every > 0) Console.WriteLine($"Sentence {sentence_idx + 1} | Loss: {loss_sum / word_count}");
					if (sentence_count >= max_sentences)
					{
						if (print_every > 0) Console.WriteLine($"Exiting training because reached max sentences {max_sentences}\nepoch: {epoch + 1}\nLoss: {loss_sum / word_count}");
						return;
					}
				}
				if (print_every > 0) Console.WriteLine($"Epoch {epoch+1} | Loss: {loss_sum / word_count}");
			}
		}
		public string Inference(string input, int max_length = MAX_LENGTH, bool evaluate = false)
		{
			model.Eval();
			string output = "";
			List<List<Value>> hiddens = Functional.ConstantMatrix(0, HIDDEN_SIZE, NETWORK_DEPTH);
			input = input.Replace(vocab.END_TOKEN, "").Replace(vocab.START_TOKEN, "").Trim();
			string[] words = input.Split(' ');
			List<Value> targets = vocab.Transform(input);
			int word_idx = 0;
			int output_len = 0;
			double loss_sum = 0.0;
			List<Value> model_input = [vocab.stoi[vocab.START_TOKEN]];
            while (true)
            {
                (List<Value> model_probs, hiddens) = model.Forward(model_input, hiddens);
				model_probs = Functional.SoftMax(model_probs);
				if (word_idx >= words.Length) 
				{
					int out_idx = Functional.multinomial(model_probs);
					model_input = [out_idx];
					output_len++;
					output += vocab.itos[out_idx] + " ";
					if(output == vocab.START_TOKEN || output_len >= MAX_LENGTH) break;
				}
				else
				{
					model_input = [vocab.stoi.GetValueOrDefault(words[word_idx], vocab.stoi[vocab.UNKWNOWN_TOKEN])];
					if (evaluate)
					{
						loss_sum += Functional.CrossEntropyLoss(model_probs, makeTarget(targets[word_idx])).data;
					}
					word_idx++;
				}
            }
			if(evaluate) Console.WriteLine(loss_sum / words.Length);
            return output;
		}
		private List<Value> makeTarget(Value y)
		{
			List<Value> output = Functional.ConstantVector(NOISE_VAL, vocab.vocab_size);
			output[(int)y.data] = CORRECT_VAL;
			return output;
		}
	}
}
