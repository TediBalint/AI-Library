using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Optim;
using AI_Library.Optim.Scheduler;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace TestProject.MakeMore
{
	public class RNNMakemore : MakeMoreBase
	{
		private const int MAX_LENGTH = 16;
		private const double NOISE_VAL = 1 / 26;
		private const double CORRECT_VAL = 0.95;
		private const int HIDDEN_SIZE = 64;
		private const int NETWORK_DEPTH = 1;

		public class RNNMakemoreModel : RNNModel
		{
			private RNN rnn_layer_1;
			private LinearLayer output_layer;
			public RNNMakemoreModel(int in_features, int hidden_features, int out_features)
			{
				rnn_layer_1 = new RNN(in_features, hidden_features);
				output_layer = new LinearLayer(hidden_features, out_features);
				param_layers = [rnn_layer_1, output_layer];
			}
			public override (List<Value>, List<List<Value>>) Forward(List<Value> x, List<List<Value>> hidden_state)
			{
				(List<Value> rnn_1_outputs, List<Value> rnn_1_hiddens) = rnn_layer_1.Forward(x, hidden_state[0]);
				return (output_layer.Forward(rnn_1_outputs), [rnn_1_hiddens]);
			}
		}

		private RNNModel model;
		public RNNMakemore(string _path, RNNModel _model, bool _is_onehot = true) : base(_path, _is_onehot)
		{
			model = _model;
		}
		public RNNMakemore(string _path, int vocab_size, bool _is_onehot = true) : base(_path, _is_onehot)  
		{
			model = new RNNMakemoreModel(vocab_size, HIDDEN_SIZE, vocab_size);
		}
		public void train(int epochs = 1, int max_words = 5000,  bool safe = true, int print_every = 100)
		{
			model.Train();
			int word_count = 0;
			Adam optimizer = new Adam(model.Parameters(), _lr: 0.001);
			StepLRScheduler scheduler = new StepLRScheduler(optimizer, 10000, 0.5);
			for (int epoch = 0; epoch < epochs; epoch++)
			{
				if (print_every > 0) Console.WriteLine($"Starting Epoch {epoch + 1}");
				int char_count = 0;
				double loss_sum = 0.0;
				for (int word_idx = 0; word_idx < words.Count; word_idx++)
				{
					word_count++;
					string word = words[word_idx] + ".";
					Value loss = 0.0;
					char input = '.';
					List<List<Value>> hiddens = getInitHiddens();
					for (int i = 0; i < word.Length; i++)
					{
						char_count++;
						char correct_char = word[i];
						int correct_idx = stoi[correct_char];
						List<Value> target = Enumerable.Repeat(new Value(NOISE_VAL), 27).ToList();
						target[correct_idx] = new Value(CORRECT_VAL);
						List<Value> model_inputs = getModelInputList(input);
						(List<Value> model_probes, List<List<Value>> new_hiddens) = model.Forward(model_inputs, hiddens);
						hiddens = new_hiddens;
						model_probes = Functional.SoftMax(model_probes);
						loss += Functional.CrossEntropyLoss(model_probes, target);
						char out_char = itos[multinomial([.. model_probes.Select(x => x.data)])];
						if (safe) input = correct_char;
						else input = out_char;
					}
					loss_sum += loss.data;
					optimizer.zero_grad();
					loss.Backward();
					optimizer.step();
					scheduler.step();
					if ((word_idx + 1) % print_every == 0 && print_every > 0) Console.WriteLine($"\tWord {word_idx + 1} | Loss: {loss_sum / char_count}");
					if (word_count > max_words)
					{
						if (print_every > 0) Console.WriteLine($"Exiting training because reached max words {max_words}\nepoch: {epoch + 1}\nLoss: {loss_sum / char_count}");
						return;
					}
				}
				if (print_every > 0) Console.WriteLine($"Epoch {epoch + 1} | Loss: {loss_sum / char_count}\n");
			}
		}
		private List<List<Value>> getInitHiddens()
		{
			List<List<Value>> output = new List<List<Value>>();
			for (int i = 0; i < NETWORK_DEPTH; i++) output.Add([.. Enumerable.Repeat(0, 27)]);
			return output;
		}
		public override string inference()
		{
			string output = "";
			List<List<Value>> hiddens = getInitHiddens();
			int idx = 0;
			do
			{
				char inp_char = itos[idx];
				char output_char = inferChar(inp_char, hiddens);
				if (output_char != '.') output += output_char;
				idx = stoi[output_char];
			}
			while (idx != 0 && output.Length < MAX_LENGTH);
			return output;
		}
		private char inferChar(char last, List<List<Value>> hiddens)
		{
			List<Value> model_inputs = getModelInputList(last);
			(List<Value> model_probes, List<List<Value>> new_hiddens) = model.Forward(model_inputs, hiddens);
			hiddens = [.. new_hiddens];
			model_probes = Functional.SoftMax(model_probes);
			int out_idx = multinomial([.. model_probes.Select(x => x.data)]);
			return itos[out_idx];
		}
	}
}
