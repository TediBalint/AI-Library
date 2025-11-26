using AI_Library.Model.Engine;
using AI_Library.Model.Layers;
using AI_Library.Utils;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

namespace AI_Library.Model
{
    public class RNN : Model
    {
        private LinearLayer _h_layer;
        public RNN(int in_features, int hidden_features, int out_features)
        {
            _h_layer = new LinearLayer(hidden_features, out_features);
                 = new ActivationLayer(Functional.Tanh);
            forward_layers = [
                new LinearLayer(in_features, hidden_features),
                    new LayerNorm(hidden_features),
                    new ActivationLayer(Functional.ReLU),
                    new LinearLayer(hidden_features, out_features),
                    ];
        }
        public List<Value> Forward(List<Value> x, List<Value> h)
        {
            List<Value> x_proj = output_layer.Forward(hidden_activation_layer.Forward(norm_layer.Forward(inp_layer.Forward(x))));
            List<Value> h_proj = _h_layer.Forward(h);
            List<Value> h_t = Functional.Add(x_proj, h_proj);
            return h_t;
        }
    }

}
