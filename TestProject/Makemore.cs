using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Optim;
using AI_Library.Utils;
using System.Net;

namespace TestProject
{
	public class Makemore
	{
        private string path;
		private List<List<double>> char_counts;
		private List<List<Value>> P;
		private Dictionary<char, int> stoi;
		private Dictionary<int, char> itos;
		private static List<string> words;

		private const int MAX_LENGTH = 16;
		private const double NOISE_VAL = 1 / 26;
		private const double CORRECT_VAL = 0.95;

		private Model model;
		private RNNMakeMoreModel modelRNN;
        public Makemore(string _path)
		{
			path = _path;
			start();
		}
		public Makemore(string _path, RNNMakeMoreModel _modelRNN)
		{
			path = _path;
			modelRNN = _modelRNN;
			start();
		}
		public Makemore(string _path, Model _model)
		{
			path = _path;
			model = _model;
			start();
		}
		private void start() 
		{
			words = File.ReadAllLines(path).ToList();
			makeStoi();
			makeCharCounts();
			makeItos();
			//setupModel();
			makeP();
		}
		private int multinomial(List<double> p)
		{
			double sum = p.Sum();
			double rand = RandomGen.GetDoubleInRange(0, sum);
			double cumulative = 0.0;
			for(int i = 0; i < p.Count; i++)
			{
				cumulative += p[i];
				if (rand <= cumulative) return i;
			}
			return p.Count - 1;
		}
		
		public void trainSEQ(int epochs = 1, int max_words = 5000, double lr = 0.01, bool safe = true, int print_every = 100)
		{
			model.Train();
			int word_count = 0;
			Adam optimizer = new Adam(model.Parameters(), _lr: lr);
			for (int epoch = 0; epoch < epochs; epoch++) 
			{
				if(print_every > 0) Console.WriteLine($"Starting Epoch {epoch+1}");
				int char_count = 0;
				double loss_sum = 0.0;
				for (int word_idx = 0; word_idx < words.Count; word_idx++)
				{
					word_count++;
					string word = words[word_idx] + ".";
					Value loss = 0.0;
					char input = '.';
					for (int i = 0; i < word.Length; i++) 
					{
						char_count++;
						char correct_char = word[i];
						int correct_idx = stoi[correct_char];
						List<Value> target = Enumerable.Repeat(new Value(NOISE_VAL), 27).ToList();
						target[correct_idx] = new Value(CORRECT_VAL);
						int in_idx = stoi[input];
						List<Value> model_probes = Functional.SoftMax(model.Forward(P[in_idx]));
						loss += Functional.CrossEntropyLoss(model_probes, target);
						char out_char = itos[multinomial([.. model_probes.Select(x => x.data)])];
						if (safe) input = correct_char;
						else input = out_char;
					}
					loss_sum += loss.data;
					optimizer.zero_grad();
					loss.Backward();
					optimizer.step();
					if((word_idx+1) % print_every == 0 && print_every > 0) Console.WriteLine($"\tWord {word_idx + 1} | Loss: {loss_sum / char_count}");
					if(word_count > max_words)
					{
						if(print_every > 0) Console.WriteLine($"Exiting training because reached max words {max_words}\nepoch: {epoch+1}\nLoss: {loss_sum / char_count}");
						return;
					}
				}
				if (print_every > 0) Console.WriteLine($"Epoch {epoch+1} | Loss: {loss_sum / char_count}\n");
			}
		}
        public void train_RNN(int epochs = 1, int max_words = 5000, double lr = 0.01, bool safe = true, int print_every = 100)
        {
            modelRNN.Train();
            int word_count = 0;
            Adam optimizer = new Adam(modelRNN.Parameters(), _lr: lr);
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
					List<Value> hiddens = [.. Enumerable.Repeat(0, 27)];
                    for (int i = 0; i < word.Length; i++)
                    {
                        char_count++;
                        char correct_char = word[i];
                        int correct_idx = stoi[correct_char];
                        List<Value> target = Enumerable.Repeat(new Value(NOISE_VAL), 27).ToList();
                        target[correct_idx] = new Value(CORRECT_VAL);
                        int in_idx = stoi[input];
						List<Value> model_probes = modelRNN.Forward(P[in_idx], hiddens);
						hiddens = model_probes;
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
		public string inference()
		{
			string output = "";
			int idx = 0;
			do
			{
				char inp_char = itos[idx];
				char output_char = inferChar(inp_char);
				if(output_char != '.') output += output_char;
				idx = stoi[output_char];
			}
			while (idx != 0 && output.Length < MAX_LENGTH);
			return output;
		}
		private char inferChar(char last)
		{
			int in_idx = stoi[last];
			List<Value> probs = P[in_idx];
			List<Value> model_probes = model.Forward(probs);
			model_probes = Functional.SoftMax(model_probes);
			int out_idx = multinomial([..model_probes.Select(x => x.data)]);
			return itos[out_idx];
		}
		private void setupModel()
		{
			if(model == null)
			{
				RandomGen.SetSeed(42);
				model = new MLP(27, [27, 27], [Functional.ReLU, Functional.Identity]);
			}
		}
		private void makeP()
		{
			P = new List<List<Value>>();
			for(int i = 0; i < char_counts.Count; i++)
			{
				P.Add(new List<Value>());
				double sum = char_counts[i].Sum();
				for(int j = 0; j < char_counts.Count; j++)
				{
					P[i].Add(new Value(char_counts[i][j] / sum, _requires_grad:false));
				}
			}
		}
		
		private void makeStoi()
		{
			stoi = new Dictionary<char, int>();
			List<char> chars = string.Join("", words).ToHashSet().ToList();
			chars.Sort();
			for (int i = 0; i < chars.Count; i++) stoi[chars[i]] = i + 1;
			stoi['.'] = 0;
		}
		private void makeItos()
		{
			itos = new Dictionary<int, char>();
			foreach (KeyValuePair<char, int> item in stoi) itos[item.Value] = item.Key;
		}
		private void makeCharCounts()
		{
			char_counts = new List<List<double>>();
			for (int i = 0; i < 27; i++)
			{ 
				char_counts.Add(new List<double>());
				for (int j = 0; j < 27; j++) char_counts[i].Add(0);
			}
			foreach (string word in words)
			{
				string chs = "." + word + ".";
				for (int i = 0; i < word.Length - 1; i++)
				{
					int ix1 = stoi[chs[i]];
					int ix2 = stoi[chs[i + 1]];
					char_counts[ix1][ix2]++;
				}
			}
		}
	}
}
