using AI_Library.Data.Dataset;
using AI_Library.Model;
using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Optim;
using AI_Library.Utils;
using System.Diagnostics;

namespace TestProject
{
	public class Program
	{
		public class MakeMoreModel : Model
		{
			public MakeMoreModel()
			{
				layers.Add(new LinearLayer(27, 32));
				layers.Add(new LayerNorm(32));
				layers.Add(new ActivationLayer(Functional.ReLU));
				layers.Add(new LinearLayer(32, 32));
				layers.Add(new LayerNorm(32));
				layers.Add(new ActivationLayer(Functional.ReLU));
				layers.Add(new LinearLayer(32, 27));
			}
		}
		public class RNNMakeMoreModel : Model
		{
			private LinearLayer _h_layer;
			private LinearLayer inp_layer;
			private LayerNorm norm_layer;
			private ActivationLayer hidden_activation_layer;
			private LinearLayer output_layer;
			private ActivationLayer output_activation_layer;

            public RNNMakeMoreModel(int in_features, int hidden_features, int out_features)
			{

				_h_layer = new LinearLayer(hidden_features, out_features);
				inp_layer = new LinearLayer(in_features, hidden_features);
				norm_layer = new LayerNorm(hidden_features);
				hidden_activation_layer = new ActivationLayer(Functional.ReLU);
				output_layer = new LinearLayer(hidden_features, out_features);
				output_activation_layer= new ActivationLayer(Functional.Tanh);
				layers = [_h_layer, inp_layer, norm_layer, hidden_activation_layer, output_layer, output_activation_layer];
            }
			public List<Value> Forward(List<Value> x, List<Value> h)
			{
				List<Value> x_proj = output_layer.Forward(hidden_activation_layer.Forward(norm_layer.Forward(inp_layer.Forward(x))));
				List<Value> h_proj = _h_layer.Forward(h);
				List<Value> h_t = Functional.Add(x_proj, h_proj);
				return h_t;
			}
		}
		static void Main(string[] args)
		{
			RandomGen.SetSeed(42);
			Model model = new MakeMoreModel();
			Makemore m = new Makemore("names.txt", model);
			m.trainSEQ(max_words:10000);
			for (int i = 0; i < 10; i++) Console.WriteLine(m.inference());
		}
		
	}
}
